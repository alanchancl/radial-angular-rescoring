"""Recompute paired IP/gamma1 metrics from every candidate; no model selection."""
import argparse, csv, hashlib, json
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from fixed_gamma1_five_seeds import ROOT, OUT, OLD, FAMILIES, NEW, seeds, freeze, read, dump, sha, write_csv

LABELS = dict(argus_ip='Argus-IP', euler_gcn='EULER GCN', euler_gru='EULER GCN+GRU',
              sage_gru='GraphSAGE+GRU', evolvegcn_o='EvolveGCN-O', gat_gru='GAT+GRU',
              argus_pairmlp='Argus-pairMLP embeddings')

def auc(v,y):
    attack=v[y>0]; background=np.sort(v[y==0])
    if not len(attack) or not len(background): return None
    lo=np.searchsorted(background,attack,'left'); hi=np.searchsorted(background,attack,'right')
    return float(np.mean((len(background)-hi+.5*(hi-lo))/len(background)))

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def audit(f,s):
    added=(f,s) in NEW
    folder=(OUT if added else OLD)/'cache/development'/f'{f}_{s}'
    if not (folder/'complete.json').exists(): return False
    dest=OUT/'audit'/f'{f}_{s}'
    if (dest/'complete.json').exists():return True
    meta=read(folder/'complete.json'); assert sha(meta['checkpoint'])==meta['checkpoint_sha256']
    dest.mkdir(parents=True,exist_ok=True)
    ident=dict(family=f,seed=s,epoch=meta['epoch'],added_seed=added)
    pf=pq.ParquetFile(folder/'edges.parquet'); digest=hashlib.sha256()
    windows=[]; attacks=[]; yy=[]; values={'ip':[],'g1':[]}; allranks={'ip':[],'g1':[]}
    total_events=0;total_pairs=0;total_candidates=0;total_hours=0
    gain_events=loss_events=gain_pairs=loss_pairs=0
    same_alert_hours=0; changed_attack_ranks=better_attack_ranks=worse_attack_ranks=0
    for i in range(pf.num_row_groups):
        names=['hour','src','dst','P','c','dot','positive_count','tie']
        tab=pf.read_row_group(i,columns=names)
        e={n:tab[n].to_numpy() for n in names}; y=e['positive_count']; n=len(y)
        assert len(np.unique(e['hour']))==1
        hour=int(e['hour'][0]); ai=np.flatnonzero(y>0); bg=y==0
        for k in ['hour','src','dst','positive_count','tie']: digest.update(e[k].tobytes())
        assert len(np.unique(e['src'].astype(np.int64)*1000000+e['dst']))==n
        total_hours+=1;total_candidates+=n;total_events+=int(y.sum());total_pairs+=len(ai);yy.append(y)
        scores={'ip':e['dot'],'g1':e['P']*((1+e['c'])/2)};tops={};rr={}
        for method,v in scores.items():
            assert np.isfinite(v).all()
            order=np.lexsort((e['dst'],e['src'],e['tie'],v));top=order[:50];tops[method]=top
            rank=np.empty(n,dtype=np.int32);rank[order]=np.arange(1,n+1);rr[method]=rank
            allranks[method].append(rank[ai]);values[method].append(v)
            w=dict(**ident,hour=hour,method=method,candidates=n,attack_events=int(y.sum()),attack_edges=len(ai),
                   detected_events=int(y[top].sum()),detected_edges=int((y[top]>0).sum()),
                   alerts=len(top),background_alerts=int(bg[top].sum()),
                   negative_cosine_background_alerts=int((bg[top]&(e['c'][top]<0)).sum()),
                   hourly_auc=auc(v,y))
            windows.append(w)
        gained=np.setdiff1d(tops['g1'],tops['ip']);lost=np.setdiff1d(tops['ip'],tops['g1'])
        gain_events+=int(y[gained].sum());loss_events+=int(y[lost].sum())
        gain_pairs+=int((y[gained]>0).sum());loss_pairs+=int((y[lost]>0).sum())
        same_alert_hours+=int(not len(gained))
        better_attack_ranks+=int((rr['g1'][ai]<rr['ip'][ai]).sum())
        worse_attack_ranks+=int((rr['g1'][ai]>rr['ip'][ai]).sum())
        changed_attack_ranks+=int((rr['g1'][ai]!=rr['ip'][ai]).sum())
        for j in ai:
            attacks.append(dict(**ident,hour=hour,src=int(e['src'][j]),dst=int(e['dst'][j]),
                                event_count=int(y[j]),P=float(e['P'][j]),c=float(e['c'][j]),
                                ip_rank=int(rr['ip'][j]),g1_rank=int(rr['g1'][j]),
                                ip_detected=bool(rr['ip'][j]<=50),g1_detected=bool(rr['g1'][j]<=50)))
    assert (total_candidates,total_events,total_pairs,total_hours)==(7442306,316,240,199)
    population_digest=digest.hexdigest(); y=np.concatenate(yy); summary=[]
    for method in ['ip','g1']:
        v=np.concatenate(values[method]);r=np.concatenate(allranks[method]);ww=[w for w in windows if w['method']==method]
        aucs=[w['hourly_auc'] for w in ww if w['hourly_auc'] is not None]
        hit=sum(w['detected_events'] for w in ww);ehit=sum(w['detected_edges'] for w in ww)
        # Independent ROC implementation, including all attacks and a fixed background sample.
        sample=np.unique(np.r_[np.flatnonzero(y>0),np.random.default_rng(24).choice(len(y),20000,replace=False)])
        assert abs(auc(v[sample],y[sample])-roc_auc_score(y[sample]>0,-v[sample]))<1e-12
        a=dict(**ident,method=method,detected_events=hit,event_recall_pct=100*hit/total_events,
               detected_edges=ehit,edge_recall_pct=100*ehit/total_pairs,
               attack_edge_median_rank=float(np.median(r)),attack_edge_p90_rank=float(np.quantile(r,.9)),
               pooled_edge_auc=auc(v,y),hourly_macro_auc=float(np.mean(aucs)),auc_eligible_hours=len(aucs),
               background_alerts=sum(w['background_alerts'] for w in ww),
               negative_cosine_background_alerts=sum(w['negative_cosine_background_alerts'] for w in ww),
               alerts=sum(w['alerts'] for w in ww),candidates=total_candidates,attack_events=total_events,attack_edges=total_pairs,hours=total_hours)
        assert a['background_alerts']+ehit==9950
        summary.append(a)
        if not added:
            old=next(x for x in rows(OLD/'analysis/development'/f'{f}_{s}'/'summary.csv') if x['method']==method)
            assert hit==int(old['detected_events']) and ehit==int(old['detected_pairs'])
            assert abs(a['pooled_edge_auc']-float(old['pooled_edge_auc']))<1e-12
            assert a['attack_edge_median_rank']==float(old['attack_pair_median_rank'])
            assert a['negative_cosine_background_alerts']==int(old['negative_cosine_intrusion'])
    ip,g1=summary
    assert gain_events-loss_events==g1['detected_events']-ip['detected_events']
    assert gain_pairs-loss_pairs==g1['detected_edges']-ip['detected_edges']
    pair=dict(**ident,ip_events=ip['detected_events'],g1_events=g1['detected_events'],
              event_delta=g1['detected_events']-ip['detected_events'],
              event_delta_pp=100*(g1['detected_events']-ip['detected_events'])/316,
              edge_delta_pp=100*(g1['detected_edges']-ip['detected_edges'])/240,
              gained_events=gain_events,lost_events=loss_events,gained_edges=gain_pairs,lost_edges=loss_pairs,
              same_alert_hours=same_alert_hours,changed_attack_ranks=changed_attack_ranks,
              better_attack_ranks=better_attack_ranks,worse_attack_ranks=worse_attack_ranks,
              ip_median_rank=ip['attack_edge_median_rank'],g1_median_rank=g1['attack_edge_median_rank'])
    for name,data in [('metrics',summary),('paired',[pair]),('windows',windows),('attacks',attacks)]: write_csv(dest/f'{name}.csv',data)
    dump(dest/'complete.json',dict(**ident,checkpoint_sha256=meta['checkpoint_sha256'],
                                 cache=str(folder),population_sha256=population_digest,
                                 old_metrics_match=not added,auc_sklearn_spotcheck=True))
    print(f'{f} {s} IP={ip["detected_events"]} g1={g1["detected_events"]} delta={pair["event_delta"]}',flush=True)
    return True

def aggregate(require_all=False):
    allmetrics=[];paired=[];digests=set();counts={}
    for f in FAMILIES:
        counts[f]=0
        for s in seeds(f):
            dest=OUT/'audit'/f'{f}_{s}'
            if not (dest/'complete.json').exists():continue
            counts[f]+=1;allmetrics+=rows(dest/'metrics.csv');paired+=rows(dest/'paired.csv')
            digests.add(read(dest/'complete.json')['population_sha256'])
    assert len(digests)==1
    if require_all: assert set(counts.values())=={5},counts
    summaries=[]
    for f in FAMILIES:
        ps=[r for r in paired if r['family']==f]
        if not ps: continue
        delta=np.array([float(r['event_delta_pp']) for r in ps])
        row=dict(family=f,seeds=len(ps),win=int((delta>0).sum()),tie=int((delta==0).sum()),loss=int((delta<0).sum()),
                 mean_delta_pp=sum(int(r['event_delta']) for r in ps)*100/(316*len(ps)),median_delta_pp=float(np.median(delta)),min_delta_pp=float(delta.min()),
                 worst_decline_pp=float(max(0,-delta.min())),delta_sd_pp=float(delta.std(ddof=1)),
                 win_rate_pct=float(100*(delta>0).mean()),noninferior_rate_pct=float(100*(delta>=0).mean()))
        for method in ['ip','g1']:
            rs=[r for r in allmetrics if r['family']==f and r['method']==method]
            for key in ['event_recall_pct','edge_recall_pct','detected_events','detected_edges','pooled_edge_auc',
                        'hourly_macro_auc','attack_edge_median_rank','background_alerts','negative_cosine_background_alerts']:
                v=np.array([float(x[key]) for x in rs]);row[f'{method}_{key}_mean']=float(v.mean())
                row[f'{method}_{key}_sd']=float(v.std(ddof=1)) if len(v)>1 else None
        summaries.append(row)
    write_csv(OUT/'all_seed_metrics.csv',allmetrics);write_csv(OUT/'all_seed_paired.csv',paired)
    write_csv(OUT/'family_summary.csv',summaries)
    totals=dict(models=len(paired),win=sum(r['win'] for r in summaries),tie=sum(r['tie'] for r in summaries),
                loss=sum(r['loss'] for r in summaries),counts=counts,all_five_seeds=set(counts.values())=={5},
                population_sha256=next(iter(digests)))
    dump(OUT/'audit_status.json',totals)
    if require_all:
        protocol=freeze()
        for name,digest in protocol['source_hashes'].items():assert sha(ROOT/'scripts'/name)==digest
        for item in protocol['old_checkpoints']:assert sha(item['checkpoint'])==item['checkpoint_sha256']
        dump(OUT/'final_validation.json',dict(old_checkpoints_unchanged=27,training_source_files_unchanged=True,
             scored_models=35,paired_conditions=70,identical_candidate_population=True,
             positive_events=316,positive_pair_hours=240,test_hours=199,candidate_pair_hours=7442306,
             old_metrics_reproduced=True,paired_turnover_reconciled=True,
             auc_independent_sklearn_check='Fixed background sample plus all attacks for every model/method',
             full_candidate_ranking=True,checkpoint_selection_unchanged=True))
    lines=['# 固定 γ=1：五种子严格配对复核','',
           'LANL 开发段；每小时 Top-50 个有向主机对；316 条红队事件、240 个攻击主机对窗口、199 个测试窗口。',
           'Mean ± SD 的 SD 使用五种子的样本标准差（ddof=1）；召回率单位为 %，差值单位为百分点。已有检查点保持原选模结果；新增种子沿用对应架构的原训练和选模流程。', '',
           f'当前完成 {len(paired)}/35 个检查点：{totals["win"]} 胜、{totals["tie"]} 平、{totals["loss"]} 负。胜平负按事件检出数的严格差值判断。','',
           '| 架构 | n | IP Event Recall | γ=1 Event Recall | 胜/平/负 | Mean Δ | Median Δ | 最差退化 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        decline=f'−{r["worst_decline_pp"]:.2f}' if r['worst_decline_pp']>0 else '0.00'
        lines.append(f'| {LABELS[r["family"]]} | {r["seeds"]} | {r["ip_event_recall_pct_mean"]:.2f} ± {r["ip_event_recall_pct_sd"]:.2f} | {r["g1_event_recall_pct_mean"]:.2f} ± {r["g1_event_recall_pct_sd"]:.2f} | {r["win"]}/{r["tie"]}/{r["loss"]} | {r["mean_delta_pp"]:+.2f} | {r["median_delta_pp"]:+.2f} | {decline} |')
    lines+=['','## 逐种子配对','',
            '| 架构 | 种子 | 原选中轮次 | IP 事件数 | γ=1 事件数 | Δ百分点 | 新增/丢失事件 | 攻击边中位名次 IP→γ1 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in paired:
        flag='（新增）' if r['added_seed']=='True' else ''
        lines.append(f'| {LABELS[r["family"]]} | {r["seed"]}{flag} | {r["epoch"]} | {r["ip_events"]} | {r["g1_events"]} | {float(r["event_delta_pp"]):+.2f} | {r["gained_events"]}/{r["lost_events"]} | {float(r["ip_median_rank"]):g}→{float(r["g1_median_rank"]):g} |')
    lines+=['','## 各架构逐种子完整指标','',
            '攻击边中位名次以 240 个攻击主机对窗口为样本、使用确定性 ordinal rank。合并 AUC 按整个测试期所有候选主机对窗口计算；小时宏平均 AUC 仅纳入同时含攻击与背景的小时。背景告警指未被红队标签标记的主机对窗口。','']
    for f in FAMILIES:
        lines += [f'### {LABELS[f]}','',
                  '| Seed | 打分 | Event R% | Edge R% | 攻击边中位名次 | 合并 AUC | 小时宏 AUC | 背景告警数 | 负余弦背景告警数 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in allmetrics:
            if r['family']!=f:continue
            lines.append(f'| {r["seed"]} | {r["method"]} | {float(r["event_recall_pct"]):.2f} | {float(r["edge_recall_pct"]):.2f} | {float(r["attack_edge_median_rank"]):g} | {float(r["pooled_edge_auc"]):.6f} | {float(r["hourly_macro_auc"]):.6f} | {r["background_alerts"]} | {r["negative_cosine_background_alerts"]} |')
        lines+=['']
    lines+=['## 口径与来源','',
            '- IP 使用缓存中的原始点积；γ=1 使用 `P*(1+c)/2`，两者均按升序选异常。所有候选边、标签、并列规则保持一致；本轮不使用 S1 置后。',
            '- Argus-pairMLP 行比较其学习到的节点表示上的 IP 和 γ=1；原生 MLP 解码结果应另列。',
            '- 原有 27 个检查点的 IP/γ1 事件数、边数、合并 AUC、中位名次与原表逐项核对；新增 8 个模型按验证 AUC+AP 选模。',
            '- 训练源文件哈希、原检查点路径和哈希见 `protocol.json`。每模型 `audit/` 内含逐小时指标、逐攻击边排名、告警新增/丢失和核验记录。',
            '- 表内五种子共享同一个开发测试段；种子间差异刻画该评估设置下的训练随机性。',
            '- `all_seed_metrics.csv` 保存未四舍五入的 70 行指标；`all_seed_paired.csv` 保存 35 个配对差值；`family_summary.csv` 保存七组汇总。','']
    (OUT/'fixed_gamma1_tables.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(totals),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--aggregate-only',action='store_true');a=p.parse_args()
    freeze()
    if not a.aggregate_only:
        for f in FAMILIES:
            for s in seeds(f):audit(f,s)
    aggregate(a.all)
