"""Complete all seven LANL families to eight seeds, preserving every old run."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from fixed_gamma1_five_seeds import ROOT, FAMILIES, read, dump, sha, write_csv

OUT=ROOT/'outputs/fixed_gamma1_eight_seeds_v1'
PREVIOUS=ROOT/'outputs/fixed_gamma1_five_seeds_v1'
GRU8=ROOT/'outputs/euler_gru_eight_seeds_v1'
NEW=[('argus_ip',s) for s in [106,107,108]]+[(f,s) for f in ['euler_gcn','sage_gru','evolvegcn_o','gat_gru','argus_pairmlp'] for s in ([20261116,20261117,20261118] if f=='euler_gcn' else [106,107,108])]

def seeds(f):return list(range(20261111,20261119)) if f.startswith('euler_') else list(range(101,109))

def source_audit(f,s):
    if (f,s) in NEW:return OUT/'audit'/f'{f}_{s}'
    if f=='euler_gru' and s>=20261116:return GRU8/'audit'/f'{f}_{s}'
    return PREVIOUS/'audit'/f'{f}_{s}'

def freeze():
    path=OUT/'protocol.json'
    if path.exists():return read(path)
    old=[]
    for f in FAMILIES:
        for s in seeds(f):
            if (f,s) in NEW:continue
            folder=source_audit(f,s);a=read(folder/'complete.json');c=read(Path(a['cache'])/'complete.json')
            assert sha(c['checkpoint'])==c['checkpoint_sha256']
            old.append(dict(family=f,seed=s,audit=str(folder),checkpoint=c['checkpoint'],
                            checkpoint_sha256=c['checkpoint_sha256'],metrics_sha256=sha(folder/'metrics.csv'),
                            paired_sha256=sha(folder/'paired.csv')))
    assert len(old)==38
    p=dict(date='2026-11-24',families={f:seeds(f) for f in FAMILIES},new_runs=NEW,old_checkpoints=old,
           task='Complete the seven-model fixed-gamma1 LANL development comparison to eight seeds each',
           dataset='outputs/boundary_405h/data/all_3600',scores=['raw dot product','P*(1+c)/2'],K=50,
           population='7442306 candidate pair-hours;316 attack events;240 attack pair-hours;199 test windows',
           training='Original per-family optimizer, features, masks, negative ratios, epoch caps and validation AUC+AP selection. No new hyperparameter search.',
           argus='Baseline branch of run_frozen_blind.train_pair, with the unrelated scale model omitted. Verify original seed101 initialization, first update, loss, sampling hashes and validation before new runs.',
           adapters='Unmodified reviewer_architecture.train; compare negative-sampling hashes with the new Argus baseline of the same seed',
           euler='Unmodified run_argus_pilot.py, Adam0.005, negative ratio10, max12, patience3',
           reporting='Every predeclared seed included. Sample SD ddof1; event-count paired wins/ties/losses; same checkpoint and candidates for IP/gamma1.',
           source_hashes={n:sha(ROOT/'scripts'/n) for n in ['run_frozen_blind.py','reviewer_architecture.py','run_argus_pilot.py','geometry_followup_cache.py','audit_fixed_gamma1.py']})
    temporary=path.with_name(f'protocol.{os.getpid()}.tmp')
    dump(temporary,p);temporary.replace(path);return p

def train_argus(seed,verification=False,*,dataset='development',output_root=OUT,data_folder=None):
    import torch
    from copy import deepcopy
    from argus_local_components import LocalModel,SOAP,TData,load_data,reference_initialization_rng,parameter_hash
    from out_activity_scalar import attach_train_history,feature_hash
    from run_initialization_factorial import digest
    from run_euler_local import link_metrics
    torch.set_num_threads(1)
    dest=(output_root/'recipe_check' if verification else output_root/dataset/'runs')/f'baseline_{seed}'
    if (dest/'selection.json').exists():return dest
    dest.mkdir(parents=True,exist_ok=True)
    folder=data_folder or ROOT/'outputs/boundary_405h/data/all_3600';manifest=read(folder/'manifest.json')
    data,rows,counts,_=load_data(folder,manifest,'train',20261111);attach_train_history(data,counts)
    reference_initialization_rng(manifest,seed)
    initial=LocalModel(data,encoder='argus',temporal='gru',flows=True);state=deepcopy(initial.state_dict());del initial
    m=LocalModel(data,encoder='argus',temporal='gru',flows=True);m.load_state_dict(state);del state
    init=dict(gcn=parameter_hash(m.gcn),head=parameter_hash(m.head),mask=digest(data.masks),data=manifest['npz_sha256'],history=feature_hash(data.out_history))
    dump(dest/'initial.json',init)
    opt=SOAP(m.parameters(),lr=.01,mode='adam',weight_decay=0.);records=[];start=1
    files=sorted(dest.glob('epoch_*.pt'))
    if files:
        ck=torch.load(files[-1],map_location='cpu',weights_only=True);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);records=ck['records'];start=ck['epoch']+1;del ck
    best=-float('inf');chosen=1;wait=0
    for r in records:
        value=r['link_validation']['auc']+r['link_validation']['ap']
        if value>best:best=value;chosen=r['epoch'];wait=0
        else:wait+=1
    for ep in range(start,2 if verification else 11):
        if wait>=3:break
        tic=time.monotonic();stream=1000000+seed*100000+ep*10007
        torch.manual_seed(stream);np.random.seed(stream);m.train();opt.zero_grad(set_to_none=True)
        z,_=m(TData.TRAIN,checkpoint_graph=True);np.random.seed(stream);ns=data.get_negative_edges(TData.TRAIN,1);nh=digest(ns)
        loss=torch.zeros((),dtype=torch.float32)
        for i in range(data.T):
            pp=m.decode(data.ei_masked(TData.TRAIN,i),z[i]);nn=m.decode(ns[i],z[i])
            loss=loss+(-torch.log(pp+1e-6).mean()-torch.log(1-nn+1e-6).mean())*.5/data.T
        assert torch.isfinite(loss);loss.backward()
        grad=float(torch.sqrt(sum(q.grad.detach().double().square().sum() for q in m.parameters() if q.grad is not None)));assert np.isfinite(grad)
        opt.step();value=float(loss.detach());del z,loss,ns,pp,nn
        m.eval()
        with torch.no_grad():
            z,_=m(TData.TRAIN);np.random.seed(stream+1);ns=data.get_negative_edges(TData.VAL,1);vh=digest(ns)
            pp=torch.cat([m.decode(data.ei_masked(TData.VAL,i),z[i]) for i in range(data.T)])
            nn=torch.cat([m.decode(ns[i],z[i]) for i in range(data.T)]);val=link_metrics(pp,nn)
        del z,ns,pp,nn
        row=dict(dataset=dataset,seed=seed,variant='baseline',epoch=ep,loss=value,gradient_l2=grad,link_validation=val,
                 training_negative_sha256=nh,validation_negative_sha256=vh,projected_negative_pairs=0,alpha=0.,seconds=time.monotonic()-tic)
        records.append(row);v=val['auc']+val['ap']
        if v>best:best=v;chosen=ep;wait=0
        else:wait+=1
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=ep,records=records),dest/f'epoch_{ep:02d}.pt')
        (dest/'training.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n')
        print(json.dumps(row),flush=True)
    dump(dest/'selection.json',dict(complete=True,selected_epoch=chosen,stop_epoch=records[-1]['epoch'],proxy_best=best,seed=seed,variant='baseline',dataset=dataset))
    return dest

def check_argus_recipe():
    import torch
    path=OUT/'recipe_check_complete.json'
    if path.exists():assert read(path)['passed'];return
    dest=train_argus(101,True);old=ROOT/'outputs/frozen_blind_v1/development/runs/baseline_101'
    assert read(dest/'initial.json')==read(old/'initial.json')
    new=torch.load(dest/'epoch_01.pt',weights_only=True,map_location='cpu');ref=torch.load(old/'epoch_01.pt',weights_only=True,map_location='cpu')
    maxdiff=max(float((v-ref['model'][k]).abs().max()) for k,v in new['model'].items())
    assert maxdiff<1e-6,maxdiff
    a=new['records'][0];b=ref['records'][0]
    for key in ['training_negative_sha256','validation_negative_sha256']:assert a[key]==b[key]
    assert abs(a['loss']-b['loss'])<1e-7
    for key in ['auc','ap']:assert abs(a['link_validation'][key]-b['link_validation'][key])<1e-7
    dump(path,dict(passed=True,original_seed=101,first_update_max_parameter_difference=maxdiff,loss_difference=a['loss']-b['loss'],initialization_and_masks_equal=True,negative_streams_equal=True,validation_equal_within_1e_7=True))

def train(f,s):
    freeze()
    if f=='argus_ip':
        check_argus_recipe();train_argus(s);return
    if f=='euler_gcn':
        dest=OUT/'runs'/f'{f}_{s}'
        if (dest/'metrics.json').exists():return
        p=read(ROOT/'outputs/boundary_405h/runs/boundary/euler_gcn_20261111_plan.json');p['seed']=s;p['seeds']=seeds(f)
        p['scope']='Eight-seed extension; original five fixed';p['precommitted_rules']=[x.replace('Three seeds per cell','Eight seeds per cell') for x in p['precommitted_rules']]
        plan=OUT/'plans'/f'{f}_{s}.json';plan.parent.mkdir(parents=True,exist_ok=True);plan.write_text(json.dumps(p,indent=2,ensure_ascii=True),encoding='ascii')
        subprocess.run([sys.executable,str(ROOT/'scripts/run_argus_pilot.py'),'--variant',f,'--seed',str(s),'--plan',str(plan),'--output',str(dest)],check=True,cwd=ROOT)
        return
    import torch
    import reviewer_architecture as ra
    torch.set_num_threads(1)
    # The original trainer audits sampled-edge hashes against the baseline run.
    reference=OUT/'development/runs'/f'baseline_{s}'/'selection.json'
    while not reference.exists():time.sleep(5)
    p=read(ROOT/'outputs/reviewer_architecture_v1/protocol.json')
    ra.OUT=OUT;ra.FROZEN=OUT;ra.protocol=lambda:p
    ra.train(f,s)

def cache(f,s):
    import torch
    import fixed_gamma1_five_seeds as base
    torch.set_num_threads(1)
    if f!='argus_ip':base.OUT=OUT;base.cache(f,s);return
    import geometry_followup_cache as gc
    gc.OUT=OUT;gc.FROZEN=OUT
    dest=OUT/'cache/development'/f'{f}_{s}'
    if (dest/'complete.json').exists():return
    r=gc.prepare(gc.GeneralReplay('development'),'development');gc.run_one(r,'development',f,s)

def audit(f,s):
    import audit_fixed_gamma1 as a
    a.OUT=OUT;a.NEW=NEW
    assert a.audit(f,s)

def aggregate(partial=False):
    import audit_fixed_gamma1 as a
    p=freeze();metrics=[];paired=[];populations=set();summary=[];cohorts=[];counts={}
    for f in FAMILIES:
        counts[f]=0
        for s in seeds(f):
            folder=source_audit(f,s)
            if not (folder/'complete.json').exists():
                assert partial,(f,s);continue
            counts[f]+=1;populations.add(read(folder/'complete.json')['population_sha256'])
            mm=a.rows(folder/'metrics.csv');pp=a.rows(folder/'paired.csv')
            for row in mm+pp:row['added_seed']=(f,s) in NEW
            metrics+=mm;paired+=pp
    assert len(populations)==1
    for f in FAMILIES:
        fp=[r for r in paired if r['family']==f];d=np.array([int(r['event_delta']) for r in fp]);n=len(d)
        row=dict(family=f,n=n,win=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()),
                 paired_win_rate_pct=float((d>0).mean()*100),
                 mean_delta_pp=float(d.mean()*100/316),delta_sd_pp=float(d.std(ddof=1)*100/316),
                 median_delta_pp=float(np.median(d)*100/316),worst_decline_pp=float(max(0,-d.min())*100/316))
        for method in ['ip','g1']:
            rs=[r for r in metrics if r['family']==f and r['method']==method]
            for key in ['event_recall_pct','edge_recall_pct','detected_events','detected_edges','pooled_edge_auc','hourly_macro_auc','attack_edge_median_rank','background_alerts','negative_cosine_background_alerts']:
                v=np.array([float(r[key]) for r in rs]);row[f'{method}_{key}_mean']=float(v.mean());row[f'{method}_{key}_sd']=float(v.std(ddof=1))
        summary.append(row)
    write_csv(OUT/'all_seed_metrics.csv',metrics);write_csv(OUT/'all_seed_paired.csv',paired);write_csv(OUT/'family_summary.csv',summary)
    status=dict(models=len(paired),scoring_conditions=len(metrics),counts=counts,win=sum(x['win'] for x in summary),tie=sum(x['tie'] for x in summary),loss=sum(x['loss'] for x in summary),population_sha256=next(iter(populations)))
    dump(OUT/'status.json',status)
    lines=['# 七组模型统一八种子：固定 γ=1 配对复核','',
           'LANL 开发段；每小时 Top-50 有向主机对；316 条攻击事件、240 个攻击主机对窗口、199 个测试窗口、7,442,306 个候选主机对窗口。',
           '各模型沿用原训练与验证选模规则；已有 38 个检查点保持不变，补训其余 18 个。所有预先指定种子均纳入。召回率单位为 %，SD 为样本标准差（ddof=1），差值单位为百分点。','',
           f'已汇总 {len(paired)}/56 个检查点：{status["win"]} 胜、{status["tie"]} 平、{status["loss"]} 负。','',
           '| 架构 | n | IP Event Recall | γ=1 Event Recall | 胜/平/负 | Mean Δ | Median Δ | 最差退化 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        worst=f'−{r["worst_decline_pp"]:.2f}' if r['worst_decline_pp'] else '0.00'
        lines.append(f'| {a.LABELS[r["family"]]} | {r["n"]} | {r["ip_event_recall_pct_mean"]:.2f} ± {r["ip_event_recall_pct_sd"]:.2f} | {r["g1_event_recall_pct_mean"]:.2f} ± {r["g1_event_recall_pct_sd"]:.2f} | {r["win"]}/{r["tie"]}/{r["loss"]} | {r["mean_delta_pp"]:+.2f} | {r["median_delta_pp"]:+.2f} | {worst} |')
    lines+=['','## 逐种子配对','',
            '| 架构 | Seed | 选中 Epoch | 本轮新增 | IP 事件数 | γ=1 事件数 | Δ百分点 | 新增/丢失事件 | 中位名次 IP→γ1 |','|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in paired:
        lines.append(f'| {a.LABELS[r["family"]]} | {r["seed"]} | {r["epoch"]} | {"是" if r["added_seed"] else "否"} | {r["ip_events"]} | {r["g1_events"]} | {float(r["event_delta_pp"]):+.2f} | {r["gained_events"]}/{r["lost_events"]} | {float(r["ip_median_rank"]):g}→{float(r["g1_median_rank"]):g} |')
    lines+=['','## 完整指标','',
            '| 架构 | Seed | 打分 | Event R% | Edge R% | 攻击边中位名次 | 合并 AUC | 小时宏 AUC | 背景告警 | 负余弦背景告警 |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f'| {a.LABELS[r["family"]]} | {r["seed"]} | {r["method"]} | {float(r["event_recall_pct"]):.2f} | {float(r["edge_recall_pct"]):.2f} | {float(r["attack_edge_median_rank"]):g} | {float(r["pooled_edge_auc"]):.6f} | {float(r["hourly_macro_auc"]):.6f} | {r["background_alerts"]} | {r["negative_cosine_background_alerts"]} |')
    lines+=['','## 统计口径','',
            '- IP 为原始点积；γ=1 为 P(1+c)/2；均按升序选异常，沿用相同哈希并列排序，无 S1 置后。',
            '- Edge Recall 与名次使用攻击主机对窗口；Event Recall 按红队事件数加权。合并 AUC 使用全测试候选，小时宏 AUC 仅平均同时含攻击与背景的小时。',
            '- Argus-pairMLP 行为其节点表示上的 IP 与 γ=1，原生 MLP 解码另属一种评分。',
            '- 八种子均基于同一个开发测试段；跨种子波动刻画该数据设置下的训练随机性。',
            '- 训练日志、检查点、完整候选缓存与逐小时/逐攻击边审计保存在 runs、development/runs、cache、audit；旧产物通过 protocol.json 关联。','']
    (OUT/'fixed_gamma1_eight_seeds.md').write_text('\n'.join(lines),encoding='utf-8')
    if not partial:
        assert set(counts.values())=={8} and len(paired)==56 and len(metrics)==112
        training_audits=[]
        for f,s in NEW:
            folder=(OUT/'development/runs'/f'baseline_{s}') if f=='argus_ip' else OUT/'runs'/f'{f}_{s}'
            records=[json.loads(x) for x in (folder/'training.jsonl').read_text().splitlines()]
            selected=max(records,key=lambda r:r['link_validation']['auc']+r['link_validation']['ap'])['epoch']
            observed=int(next(r['epoch'] for r in paired if r['family']==f and int(r['seed'])==s))
            assert selected==observed,(f,s,selected,observed)
            matched=0
            if f not in ['argus_ip','euler_gcn']:
                reference=[json.loads(x) for x in (OUT/'development/runs'/f'baseline_{s}'/'training.jsonl').read_text().splitlines()]
                for r,b in zip(records,reference):
                    for key in ['training_negative_sha256','validation_negative_sha256']:assert r[key]==b[key],(f,s,r['epoch'],key)
                    matched+=1
            training_audits.append(dict(family=f,seed=s,trained_epochs=len(records),selected_epoch=selected,validation_selection_verified=True,matched_sampling_epochs=matched))
        dump(OUT/'training_audit.json',training_audits)
        for r in p['old_checkpoints']:
            assert sha(r['checkpoint'])==r['checkpoint_sha256']
            for n in ['metrics','paired']:assert sha(Path(r['audit'])/f'{n}.csv')==r[f'{n}_sha256']
        for n,h in p['source_hashes'].items():assert sha(ROOT/'scripts'/n)==h
        assert read(OUT/'recipe_check_complete.json')['passed']
        dump(OUT/'complete.json',dict(**status,old_checkpoints_unchanged=38,new_models=18,all_eight_seeds=True,training_sources_unchanged=True,paired_population_identical=True))
    print(json.dumps(status),flush=True)

def queue(lane):
    freeze();logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    families=(['gat_gru'] if lane=='gat' else ['evolvegcn_o','gat_gru'] if lane=='fast' else ['argus_pairmlp'] if lane=='mlp' else ['argus_ip','argus_pairmlp'] if lane=='heavy' else ['euler_gcn','sage_gru','evolvegcn_o','gat_gru'])
    jobs=[(f,s) for f in families for s in ([20261116,20261117,20261118] if f=='euler_gcn' else [106,107,108])]
    for f,s in jobs:
        for mode in ['train','cache','audit']:
            print(f'START {mode} {f} {s}',flush=True)
            with (logs/f'{f}_{s}_{mode}.log').open('a',encoding='utf-8') as stream:
                subprocess.run([sys.executable,str(Path(__file__)),mode,'--family',f,'--seed',str(s)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            print(f'DONE {mode} {f} {s}',flush=True)
    dump(OUT/f'{lane}_complete.json',dict(completed=True,jobs=jobs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['queue','train','cache','audit','aggregate','check']);p.add_argument('--family',choices=FAMILIES);p.add_argument('--seed',type=int);p.add_argument('--lane',choices=['heavy','other','mlp','fast','gat']);p.add_argument('--partial',action='store_true');args=p.parse_args()
    freeze()
    if args.mode=='queue':queue(args.lane)
    elif args.mode=='aggregate':aggregate(args.partial)
    elif args.mode=='check':check_argus_recipe()
    else:
        import fixed_gamma1_five_seeds as base
        base.OUT=OUT
        with base.job_lock(f'{args.family}_{args.seed}'):
            globals()[args.mode](args.family,args.seed)
