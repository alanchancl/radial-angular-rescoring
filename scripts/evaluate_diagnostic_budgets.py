"""Comparable alert budgets, with explicit alarm units and label-free tie policies."""
import csv
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]

def read_score_arrays(path,columns=None):
    """Read directly into final NumPy arrays; avoid two full wide-table copies."""
    pf=pq.ParquetFile(path);schema=pf.schema_arrow
    if columns is None:columns=schema.names
    arrays={c:np.empty(pf.metadata.num_rows,dtype=pa.array([],type=schema.field(c).type).to_numpy(zero_copy_only=False).dtype) for c in columns}
    offset=0
    for batch in pf.iter_batches(batch_size=262144,columns=columns):
        for c in columns:arrays[c][offset:offset+len(batch)]=batch.column(batch.schema.get_field_index(c)).to_numpy()
        offset+=len(batch)
    assert offset==pf.metadata.num_rows
    return arrays

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def hash_keys(start,src,dst):
    # SplitMix64, using keys only; neither labels nor input row order break ties.
    x=np.asarray(start,dtype=np.uint64)*np.uint64(0x9E3779B97F4A7C15)
    x^=np.asarray(src,dtype=np.uint64)*np.uint64(0xBF58476D1CE4E5B9)
    x^=np.asarray(dst,dtype=np.uint64)*np.uint64(0x94D049BB133111EB)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return x^(x>>np.uint64(31))

def tied_budget(score,weight,budget):
    """Inclusion probabilities under uniform random tie breaking, not actual TPs."""
    ans=np.zeros(len(score),dtype=float)
    if budget<=0:return ans
    if weight.sum()<=budget:return np.ones(len(score))
    order=np.argsort(-score,kind='stable');cum=np.cumsum(weight[order])
    boundary=score[order[np.searchsorted(cum,budget,side='left')]]
    above=score>boundary;equal=score==boundary
    ans[above]=1
    ans[equal]=(budget-weight[above].sum())/weight[equal].sum()
    assert np.isclose(ans@weight,budget)
    return ans

def weighted_quantiles(score,weight,quantiles):
    order=np.argsort(score,kind='stable');s=score[order];c=np.cumsum(weight[order])
    if not len(c) or c[-1]==0:return [None]*len(quantiles)
    return [float(s[np.searchsorted(c,int(np.ceil((c[-1]-1)*q)),side='right')]) for q in quantiles]

def selections(a):
    score=a['anomaly_score'];n=a['count'];p=a['positive_count']
    hour=(a['window_end']-1)//3600
    assert np.all(hour[1:]>=hour[:-1])
    bounds=np.r_[0,np.flatnonzero(np.diff(hour))+1,len(hour)]
    h=hash_keys(a['window_start'],a['src_id'],a['dst_id'])
    for k in [10,50,100]:
        pair=np.zeros(len(score));event=np.zeros(len(score))
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            ix=np.arange(lo,hi)
            order=np.lexsort((a['dst_id'][ix],a['src_id'][ix],a['window_start'][ix],h[ix],-score[ix]))
            pair[ix[order[:k]]]=1
            event[ix]=tied_budget(score[ix],n[ix],k)
        yield f'pair_alerts_per_hour_{k}',pair,False
        yield f'event_alerts_per_hour_{k}_tie_expected',event,True
    for q in [.0001,.001]:
        yield f'test_background_rate_{q}_retrospective_tie_expected',tied_budget(score,n-p,int(np.floor((n-p).sum()*q))),True

def build_pilot_tags(out):
    con=duckdb.connect(str(out/'history.duckdb'),read_only=True)
    con.execute("SET memory_limit='1000MB'; SET threads=4")
    hosts=json.loads((ROOT/'outputs/lmdeval_argus_pilot_data/hosts.json').read_text())
    con.register('hostids',pa.table({'host':hosts,'id':np.arange(len(hosts))}))
    expressions=[]
    for history in ['train','rolling']:
        for s in ['S1','S2','S3']:
            expressions.extend([f"count(*) FILTER (WHERE {history}_stratum='{s}') {history}_{s}_count",
                f"count(*) FILTER (WHERE {history}_stratum='{s}' AND is_redteam) {history}_{s}_positive"])
    expressions.extend(["count(*) FILTER(WHERE high_activity_src) high_activity_count",
        "count(*) FILTER(WHERE high_activity_src AND is_redteam) high_activity_positive"])
    tab=con.execute(f"""SELECT (147600+floor((time-147600)/3600)*3600)::BIGINT window_start,
        s.id src_id,d.id dst_id,{','.join(expressions)} FROM tagged
        JOIN hostids s ON src_host=s.host JOIN hostids d ON dst_host=d.host
        WHERE time>=147600 AND time<259200 GROUP BY ALL ORDER BY window_start,src_id,dst_id""").fetch_arrow_table()
    pq.write_table(tab,out/'pilot_edge_strata.parquet',compression='zstd')
    con.close();return tab

def evaluate(a,tags,identity,thresholds):
    rows=[];strata=[];drift=[]
    n=a['count'];p=a['positive_count'];score=a['anomaly_score']
    for history in ['train','rolling']:
        np.testing.assert_array_equal(sum(tags[f'{history}_{s}_count'] for s in ['S1','S2','S3']),n)
        np.testing.assert_array_equal(sum(tags[f'{history}_{s}_positive'] for s in ['S1','S2','S3']),p)
    for name,w,expected in selections(a):
        chosen=np.flatnonzero(w);ww=w[chosen]
        tp=float(ww@p[chosen]);bg=float(ww@(n[chosen]-p[chosen]))
        rows.append({**identity,'budget':name,'tie_expected':expected,'positive_events':int(p.sum()),
            'detected_positive_events':tp,'recall':tp/max(1,p.sum()),'background_event_alerts':bg,
            'selected_pair_windows':float(w.sum()) if name.startswith('pair_alerts') else None,
            'background_event_rate':bg/max(1,(n-p).sum())})
        for history in ['train','rolling']:
            for s in ['S1','S2','S3']:
                sp=tags[f'{history}_{s}_positive'];sc=tags[f'{history}_{s}_count']
                stp=float(ww@sp[chosen])
                strata.append({**identity,'budget':name,'history':history,'stratum':s,
                    'positive_events':int(sp.sum()),'detected_positive_events':stp,
                    'recall':stp/sp.sum() if sp.sum() else None,'background_alert_events':float(ww@(sc[chosen]-sp[chosen]))})
        if 'high_activity_count' in tags:
            sp=tags['high_activity_positive'];sc=tags['high_activity_count'];stp=float(ww@sp[chosen])
            strata.append({**identity,'budget':name,'history':'training_activity','stratum':'S4_overlay',
                'positive_events':int(sp.sum()),'detected_positive_events':stp,
                'recall':stp/sp.sum() if sp.sum() else None,'background_alert_events':float(ww@(sc[chosen]-sp[chosen]))})
        if 'prior_background_positive' in tags:
            sp=tags['prior_background_positive'];stp=float(ww@sp[chosen])
            strata.append({**identity,'budget':name,'history':'rolling','stratum':'S1_prior_unlabelled_background',
                'positive_events':int(sp.sum()),'detected_positive_events':stp,
                'recall':stp/sp.sum() if sp.sum() else None,'background_alert_events':None})
    for q,t in thresholds.items():
        selected=score>t;hour=(a['window_end']-1)//3600
        bounds=np.r_[0,np.flatnonzero(np.diff(hour))+1,len(hour)]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            ix=slice(lo,hi);chosen=np.flatnonzero(selected[ix])+lo;bg=int((n[ix]-p[ix]).sum())
            drift.append({**identity,'calibration_target':q,'threshold':t,'hour_index':int(hour[lo]),
                'background_events':bg,'background_alert_events':int((n[chosen]-p[chosen]).sum()),
                'positive_events':int(p[ix].sum()),'detected_positive_events':int(p[chosen].sum()),
                'pair_alerts':int(len(chosen)),'actual_background_rate':float((n[chosen]-p[chosen]).sum()/max(1,bg))})
    # Matched stratum, real observed connections only, not sampled nonedges.
    wpos=tags['rolling_S2_positive'];wbg=tags['rolling_S2_count']-wpos
    xp=np.flatnonzero(wpos);xb=np.flatnonzero(wbg)
    overlap={'within_rolling_S2_attack_vs_background_AUC':float(roc_auc_score(
        np.r_[np.ones(len(xp)),np.zeros(len(xb))],np.r_[score[xp],score[xb]],
        sample_weight=np.r_[wpos[xp],wbg[xb]])) if wpos.sum() and wbg.sum() else None,
        'S2_positive_events':int(wpos.sum()),'S2_background_events':int(wbg.sum())}
    quantiles=[0,.1,.25,.5,.75,.9,1]
    for label,ix,weight in [('attack',xp,wpos),('background',xb,wbg)]:
        for q,v in zip(quantiles,weighted_quantiles(score[ix],weight[ix],quantiles)):
            overlap[f'S2_{label}_score_q{q}']=v
    return rows,strata,drift,overlap

def main():
    out=ROOT/'outputs/diagnostic_v2';tagtab=build_pilot_tags(out)
    tags={c:tagtab[c].to_numpy() for c in tagtab.column_names}
    plan=json.loads((ROOT/'lmdeval_argus_pilot_protocol.json').read_text())
    allrows=[];allstrata=[];alldrift=[];overlaps=[]
    for variant in plan['variants']:
        folder=ROOT/plan['output']/variant
        tab=pq.read_table(folder/'test_scores.parquet')
        a={c:v.to_numpy() for c,v in zip(tab.column_names,tab.columns)}
        for c in ['window_start','src_id','dst_id']:np.testing.assert_array_equal(a[c],tags[c])
        m=json.loads((folder/'metrics.json').read_text())
        thresholds={k:v['threshold'] for k,v in m['thresholds'].items()}
        rows,strata,drift,overlap=evaluate(a,tags,{'variant':variant,'seed':plan['seed']},thresholds)
        allrows+=rows;allstrata+=strata;alldrift+=drift;overlaps.append({'variant':variant,**overlap})
    write_csv(out/'pilot_equal_budget.csv',allrows);write_csv(out/'pilot_stratified_recall.csv',allstrata)
    write_csv(out/'pilot_threshold_drift.csv',alldrift);write_csv(out/'pilot_proxy_diagnostic.csv',overlaps)
    (out/'budget_protocol.json').write_text(json.dumps({'status':'completed','models':plan['variants'],
        'primary_alarm_unit':'directed host pair per model snapshot; evaluated in clock hour containing snapshot end',
        'event_budget':'uniform random tie-breaking expectation, including identical-score events within an edge; fractional detections are expectations',
        'pair_ties':'deterministic key-only SplitMix64 hash, then keys; no labels used',
        'fixed_test_background_rate':'retrospective ranking diagnostic using test labels, NOT deployable calibration',
        'threshold_drift':'calibration-only threshold applied unchanged to each test hour',
        'history':'strictly preceding events; tags never enter model or scoring',
        'caveats':['current-window retrospective scoring','background labels are incomplete','one seed, three-day existing models',
                   'pair alerts can cover multiple events; pair budget is not an event budget']},indent=2))
    print(json.dumps({'pair_top100':[r for r in allrows if r['budget']=='pair_alerts_per_hour_100'],'overlap':overlaps},indent=2))

if __name__=='__main__':main()
