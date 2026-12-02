"""Precommitted three-seed extension of the fixed gamma=1 paired audit."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
import fixed_gamma1_five_seeds as base
from fixed_gamma1_five_seeds import ROOT, read, dump, sha, write_csv

PREVIOUS=ROOT/'outputs/fixed_gamma1_five_seeds_v1'
OUT=ROOT/'outputs/euler_gru_eight_seeds_v1'
NEW_SEEDS=[20261116,20261117,20261118]
ALL_SEEDS=list(range(20261111,20261119))

def freeze():
    path=OUT/'protocol.json'
    if path.exists():return read(path)
    old=[]
    for seed in ALL_SEEDS[:5]:
        folder=PREVIOUS/'audit'/f'euler_gru_{seed}'
        a=read(folder/'complete.json');c=read(Path(a['cache'])/'complete.json')
        assert sha(c['checkpoint'])==c['checkpoint_sha256']
        old.append(dict(seed=seed,checkpoint=c['checkpoint'],checkpoint_sha256=c['checkpoint_sha256'],
                        audit=str(folder),metrics_sha256=sha(folder/'metrics.csv'),paired_sha256=sha(folder/'paired.csv'),
                        population_sha256=a['population_sha256']))
    p=dict(date='2026-11-24',family='euler_gru',new_seeds=NEW_SEEDS,all_seeds=ALL_SEEDS,
           old_five=old,training='Unchanged run_argus_pilot.py: Adam lr0.005, negative ratio10, max12 epochs, patience3, validation AUC+AP checkpoint selection',
           initialization_and_masks='Same original recipe; seed changes initialization, holdout mask and negative streams',
           evaluation='Same development population; 316 attack events,240 attack pair-hours,199 windows; Top50/h; unchanged deterministic ties; IP vs fixed gamma1 only',
           selection='All three added seeds included regardless of results; no test-based checkpoint or gamma choice',
           source_hashes={name:sha(ROOT/'scripts'/name) for name in ['run_argus_pilot.py','geometry_followup_cache.py','audit_fixed_gamma1.py']})
    dump(path,p);return p

def train(seed):
    freeze();dest=OUT/'runs'/f'euler_gru_{seed}'
    if (dest/'metrics.json').exists():return
    p=read(ROOT/'outputs/boundary_405h/runs/boundary/euler_gru_20261111_plan.json')
    p['seed']=seed;p['seeds']=ALL_SEEDS;p['scope']='Three additional Euler GCN+GRU seeds; old five checkpoints fixed'
    p['precommitted_rules']=[x.replace('Three seeds per cell','Eight Euler GCN+GRU seeds') for x in p['precommitted_rules']]
    plan=OUT/'plans'/f'euler_gru_{seed}.json';plan.parent.mkdir(parents=True,exist_ok=True)
    plan.write_text(json.dumps(p,indent=2,ensure_ascii=True),encoding='ascii')
    subprocess.run([sys.executable,str(ROOT/'scripts/run_argus_pilot.py'),'--variant','euler_gru',
                    '--seed',str(seed),'--plan',str(plan),'--output',str(dest)],check=True,cwd=ROOT)

def cache(seed):
    base.OUT=OUT
    base.cache('euler_gru',seed)

def audit(seed):
    import audit_fixed_gamma1 as a
    a.OUT=OUT;a.NEW=[('euler_gru',s) for s in NEW_SEEDS]
    assert a.audit('euler_gru',seed)

def aggregate():
    import audit_fixed_gamma1 as a
    protocol=freeze();metrics=[];pairs=[];population=set()
    for seed in ALL_SEEDS:
        folder=(OUT if seed in NEW_SEEDS else PREVIOUS)/'audit'/f'euler_gru_{seed}'
        population.add(read(folder/'complete.json')['population_sha256'])
        mm=a.rows(folder/'metrics.csv');pp=a.rows(folder/'paired.csv')
        # This export's cohort flag refers to the present three-seed extension.
        for row in mm+pp:row['added_seed']=seed in NEW_SEEDS
        metrics+=mm;pairs+=pp
    assert len(population)==1 and len(metrics)==16 and len(pairs)==8
    cohorts=[]
    for label,ss in [('previous5',ALL_SEEDS[:5]),('added3',NEW_SEEDS),('all8',ALL_SEEDS)]:
        pp=[x for x in pairs if int(x['seed']) in ss];d=np.array([int(x['event_delta']) for x in pp])
        row=dict(cohort=label,n=len(ss),win=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()),
                 mean_delta_pp=float(d.mean()*100/316),median_delta_pp=float(np.median(d)*100/316),
                 worst_decline_pp=float(max(0,-d.min())*100/316))
        for method in ['ip','g1']:
            mm=[x for x in metrics if int(x['seed']) in ss and x['method']==method]
            for k in ['event_recall_pct','edge_recall_pct','pooled_edge_auc','hourly_macro_auc',
                      'attack_edge_median_rank','background_alerts','negative_cosine_background_alerts']:
                v=np.array([float(x[k]) for x in mm]);row[f'{method}_{k}_mean']=float(v.mean());row[f'{method}_{k}_sd']=float(v.std(ddof=1))
        cohorts.append(row)
    write_csv(OUT/'all_seed_metrics.csv',metrics);write_csv(OUT/'all_seed_paired.csv',pairs);write_csv(OUT/'cohort_summary.csv',cohorts)
    lines=['# EULER GCN+GRU：八种子固定 γ=1 配对复核','',
           '新增种子为 20261116、20261117、20261118；原有五个检查点与选模结果保持不变。LANL 开发段、316 条攻击事件、240 个攻击主机对窗口、199 个测试窗口；每小时 Top-50 主机对。',
           '召回率单位为 %，Mean ± SD 使用跨种子样本标准差（ddof=1）。Δ 单位为百分点；胜平负按事件检出数的严格差值判断。','',
           '| 队列 | n | IP Event Recall | γ=1 Event Recall | 胜/平/负 | Mean Δ | Median Δ | 最差退化 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in cohorts:
        lines.append(f'| {r["cohort"]} | {r["n"]} | {r["ip_event_recall_pct_mean"]:.2f} ± {r["ip_event_recall_pct_sd"]:.2f} | {r["g1_event_recall_pct_mean"]:.2f} ± {r["g1_event_recall_pct_sd"]:.2f} | {r["win"]}/{r["tie"]}/{r["loss"]} | {r["mean_delta_pp"]:+.2f} | {r["median_delta_pp"]:+.2f} | {r["worst_decline_pp"]:.2f} |')
    lines+=['','## 逐种子事件检出','',
            '| 种子 | 选中 Epoch | IP 检出 | γ=1 检出 | IP Recall% | γ=1 Recall% | Δ百分点 | 新增/丢失事件 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        lines.append(f'| {r["seed"]} | {r["epoch"]} | {r["ip_events"]} | {r["g1_events"]} | {100*int(r["ip_events"])/316:.2f} | {100*int(r["g1_events"])/316:.2f} | {float(r["event_delta_pp"]):+.2f} | {r["gained_events"]}/{r["lost_events"]} |')
    lines+=['','## 完整指标','',
            '| Seed | 打分 | Event R% | Edge R% | 攻击边中位名次 | 合并 AUC | 小时宏 AUC | 背景告警 | 负余弦背景告警 |',
            '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f'| {r["seed"]} | {r["method"]} | {float(r["event_recall_pct"]):.2f} | {float(r["edge_recall_pct"]):.2f} | {float(r["attack_edge_median_rank"]):g} | {float(r["pooled_edge_auc"]):.6f} | {float(r["hourly_macro_auc"]):.6f} | {r["background_alerts"]} | {r["negative_cosine_background_alerts"]} |')
    lines+=['','所有种子共享同一开发测试段。名次采用原确定性 ordinal rank；合并 AUC 使用所有候选主机对窗口，小时宏 AUC 仅纳入同时含攻击与背景的小时。背景指未标记红队的候选。',
            '新增三种子遵循原架构的初始化、留出边和负采样随种子变化的规则；每个检查点内部的 IP 与 γ=1 比较严格配对。','']
    (OUT/'euler_gru_eight_seeds.md').write_text('\n'.join(lines),encoding='utf-8')
    for r in protocol['old_five']:
        assert sha(r['checkpoint'])==r['checkpoint_sha256']
        for name in ['metrics','paired']:assert sha(Path(r['audit'])/f'{name}.csv')==r[f'{name}_sha256']
    for name,h in protocol['source_hashes'].items():assert sha(ROOT/'scripts'/name)==h
    dump(OUT/'complete.json',dict(models=8,added_models=3,conditions=16,old_five_unchanged=True,
         candidate_population_identical=True,population_sha256=next(iter(population)),summary=cohorts))
    print(json.dumps(cohorts,indent=2),flush=True)

def queue():
    freeze();logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    for seed in NEW_SEEDS:
        for mode in ['train','cache','audit']:
            print(f'START {mode} {seed}',flush=True)
            with (logs/f'{seed}_{mode}.log').open('a',encoding='utf-8') as f:
                subprocess.run([sys.executable,str(Path(__file__)),mode,'--seed',str(seed)],
                               cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
            print(f'DONE {mode} {seed}',flush=True)
    aggregate()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['queue','train','cache','audit','aggregate']);p.add_argument('--seed',type=int,choices=NEW_SEEDS);args=p.parse_args()
    if args.mode=='queue':queue()
    elif args.mode=='aggregate':aggregate()
    else:globals()[args.mode](args.seed)
