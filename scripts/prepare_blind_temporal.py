"""Build the preregistered day10-20 holdout with the existing auth/flow definition."""
import csv,hashlib,json,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import duckdb
from audit_lanl import COLS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/frozen_blind_v1'
LO=864000;CUT=1009800;TEST=1011600;END=1728000
RANGES=[['train',LO,CUT],['calibration',CUT,TEST],['test',TEST,END]]

def freeze():
    OUT.mkdir(exist_ok=True)
    source=['activity_radial_fusion.py','conditional_radial_stop.py','argus_local_components.py','out_activity_scalar.py','run_euler_local.py']
    cfg=dict(version=1,created_before_new_training=True,seeds=[101,102,103,104,105],
        models=['baseline','scale'],scores=['raw_dot','norm_product','shift_gamma2'],gamma=2,topk=50,
        train_max_epochs=10,selection='Original AUC+AP strict improvement with patience3; stop at patience or epoch10; only selected checkpoint evaluated.',
        optimizer=dict(name='vendored SOAP Adam',lr=.01,weight_decay=0.),
        seed_streams='init=seed; mask=20261111 fixed; dropout/trainneg=1000000+seed*100000+epoch*10007; valneg=trainneg+1. Paired models share all streams.',
        init='reference_initialization_rng(dataset manifest, seed); fresh whole-model initialization, no AA/AB mixtures',
        scale='Frozen Method B: all final node outputs times (1+alpha*strict-prefix-log1p-outgoing-event-count); alpha0, Adam then clamp>=0; conditional negative radial projection.',
        history='TRAIN mask only for training. Evaluation accumulates all past completed windows, excludes present/future. No test-history freezing in confirmatory matrix.',
        datasets=dict(development='outputs/boundary_405h/data/all_3600',temporal='outputs/frozen_blind_v1/temporal/data'),
        temporal_ranges=RANGES,development_ranges=[['train',0,145800],['calibration',145800,147600],['test',147600,864000]],
        temporal_choice='First adjacent nonoverlapping ten-day block; chosen before model scores. C18025 has no redteam event after day10.',
        evaluation='Window-end reconstruction, transductive per-block vocabulary, all observed candidate pairs; unique matched redteam auth rows are weights; same label-free hash tie break.',
        primary='Paired per-seed detected event count / recall at hourly Top50; each score predeclared. Mean, sample SD, min/max and all seed results. Collapse: recall <= 10/316, plus raw count<=10 descriptive.',
        uncertainty='Paired seed bootstrap CI and exact sign-flip test; n=5 per block, no best-score picking. Different blocks reported separately, equal-weight seed summaries.',
        conclusions='Compare B against BOTH baseline norm_product and baseline shift_gamma2, retaining baseline raw score. Mixed or negative results retained.',
        scope='Fresh-seed evaluation on reused development block, and temporally held-out block already known through label/history audit. Same LANL environment; not cross-dataset external generalization.',
        fixed_module_sha256={n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in source})
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==cfg
    else:p.write_text(json.dumps(cfg,indent=2))
    return cfg

def main():
    freeze();out=OUT/'temporal';out.mkdir(exist_ok=True);view=out/'events';view.mkdir(exist_ok=True)
    audit=ROOT/'outputs/audit_full';raw=Path('E:/datasets/LANL/auth.txt');st=raw.stat();a=json.loads((audit/'summary.json').read_text())
    assert a['complete_scan'] and a['timestamp_backsteps']==0 and (st.st_size,st.st_mtime_ns)==(a['auth_bytes'],a['auth_mtime_ns'])
    if not (out/'extraction.json').exists():
        assert not list(view.glob('*.parquet')),'Incomplete extraction retained; inspect before restart'
        pos=pa.array([int(r['event_row']) for r in csv.DictReader((audit/'unique_matched_auth.csv').open())],type=pa.int64())
        amb=pa.array([int(r['event_row']) for r in csv.DictReader((audit/'ambiguous_matched_auth.csv').open())],type=pa.int64())
        reader=pacsv.open_csv(raw,read_options=pacsv.ReadOptions(column_names=COLS,block_size=32*1024*1024),convert_options=pacsv.ConvertOptions(column_types={c:pa.int64() if c=='time' else pa.string() for c in COLS},strings_can_be_null=False))
        total=kept=positives=ambiguous=0;tic=time.monotonic();last=tic
        for i,b in enumerate(reader):
            tab=pa.Table.from_batches([b]);ts=tab['time'].to_numpy();ids=np.arange(total+1,total+len(tab)+1,dtype=np.int64);total+=len(tab)
            if ts[-1]>=LO:
                tab=tab.append_column('event_row',pa.array(ids))
                valid=pc.and_(pc.and_(pc.greater_equal(tab['time'],LO),pc.less(tab['time'],END)),pc.and_(pc.equal(tab['orientation'],'LogOn'),pc.not_equal(tab['src_host'],tab['dst_host'])))
                tab=tab.filter(valid)
                if len(tab):
                    p=pc.is_in(tab['event_row'],value_set=pos);am=pc.is_in(tab['event_row'],value_set=amb)
                    tab=tab.append_column('is_redteam',p).append_column('ambiguous_label',am)
                    pq.write_table(tab,view/f'{i:05d}.parquet',compression='zstd');kept+=len(tab);positives+=pc.sum(p).as_py();ambiguous+=pc.sum(am).as_py()
            if time.monotonic()-last>25:
                print(json.dumps(dict(phase='extract',scanned=total,kept=kept,last_time=int(ts[-1]),seconds=time.monotonic()-tic)),flush=True);last=time.monotonic()
            if ts[-1]>=END:break
        assert raw.stat().st_size==st.st_size and raw.stat().st_mtime_ns==st.st_mtime_ns
        (out/'extraction.json').write_text(json.dumps(dict(complete=True,kept=kept,positives=positives,ambiguous=ambiguous,source_size=st.st_size,source_mtime=st.st_mtime_ns,seconds=time.monotonic()-tic),indent=2))
    data=out/'data';data.mkdir(exist_ok=True);(data/'shards').mkdir(exist_ok=True)
    if (data/'manifest.json').exists():return
    con=duckdb.connect(str(out/'build.duckdb'));con.execute("SET memory_limit='1000MB'; SET threads=2; SET preserve_insertion_order=false")
    con.execute(f"CREATE OR REPLACE VIEW events AS SELECT * FROM read_parquet('{view.as_posix()}/*.parquet')")
    hosts=[r[0] for r in con.execute('SELECT src_host FROM events UNION SELECT dst_host FROM events ORDER BY 1').fetchall()]
    con.register('hostids',pa.table({'host':hosts,'id':np.arange(len(hosts))}))
    expr=f'(CASE WHEN time<{CUT} THEN {LO}+floor((time-{LO})/3600)*3600 WHEN time<{TEST} THEN {CUT}+floor((time-{CUT})/3600)*3600 ELSE {TEST}+floor((time-{TEST})/3600)*3600 END)::BIGINT'
    con.execute(f'''CREATE OR REPLACE TABLE ag AS SELECT {expr} window_start,s.id src_id,d.id dst_id,count(*)::BIGINT count,sum(is_redteam::INT)::BIGINT positive_count,
        sum(starts_with(src_user,'C')::INT)::BIGINT computer,sum(starts_with(src_user,'U')::INT)::BIGINT usr,
        sum((NOT starts_with(src_user,'C') AND NOT starts_with(src_user,'U'))::INT)::BIGINT other,
        count(*) FILTER(WHERE auth_type='NTLM')::BIGINT ntlm_count,count(*) FILTER(WHERE auth_type='NTLM' AND is_redteam)::BIGINT ntlm_positive
        FROM events JOIN hostids s ON src_host=s.host JOIN hostids d ON dst_host=d.host GROUP BY ALL''')
    print(json.dumps(dict(phase='auth_aggregated',hosts=len(hosts))),flush=True)
    flow=Path('E:/datasets/LANL/flows.txt');fst=flow.stat()
    types="{'time':'BIGINT','duration':'VARCHAR','src':'VARCHAR','src_port':'VARCHAR','dst':'VARCHAR','dst_port':'VARCHAR','protocol':'VARCHAR','packets':'VARCHAR','bytes':'VARCHAR'}"
    con.execute(f'''CREATE OR REPLACE TABLE fg AS SELECT {expr} window_start,s.id src_id,d.id dst_id,count(*)::BIGINT flow_count,
        avg(duration::DOUBLE) duration_mean,stddev_pop(duration::DOUBLE) duration_std,avg(packets::DOUBLE) packets_mean,stddev_pop(packets::DOUBLE) packets_std,avg(bytes::DOUBLE) bytes_mean,stddev_pop(bytes::DOUBLE) bytes_std
        FROM read_csv('{flow.as_posix()}',header=false,columns={types}) JOIN hostids s ON src=s.host JOIN hostids d ON dst=d.host
        WHERE time>={LO} AND time<{END} AND NOT contains(duration,'?') AND NOT contains(src_port,'?') AND NOT contains(dst_port,'?') AND NOT contains(protocol,'?') AND NOT contains(packets,'?') AND NOT contains(bytes,'?') GROUP BY ALL''')
    assert (fst.st_size,fst.st_mtime_ns)==(flow.stat().st_size,flow.stat().st_mtime_ns)
    starts=[r[0] for r in con.execute('SELECT DISTINCT window_start FROM ag ORDER BY 1').fetchall()];snapshots=[];digest=hashlib.sha256()
    cols=['flow_count','duration_mean','duration_std','packets_mean','packets_std','bytes_mean','bytes_std'];fc=','.join(f'coalesce(fg.{c},0) {c}' for c in cols)
    for i,start in enumerate(starts):
        tab=con.execute(f'SELECT ag.*,{fc} FROM ag LEFT JOIN fg USING(window_start,src_id,dst_id) WHERE window_start={start} ORDER BY src_id,dst_id').fetch_arrow_table()
        a={c:tab[c].to_numpy() for c in tab.column_names}
        arrays=dict(ei=np.stack([a['src_id'],a['dst_id']]),count=a['count'],positive_count=a['positive_count'],attrs=np.column_stack([a[c] for c in ['computer','usr','other']+cols]).astype(np.float32),ntlm_count=a['ntlm_count'],ntlm_positive=a['ntlm_positive'])
        assert np.isfinite(arrays['attrs']).all() and (arrays['count']>=arrays['positive_count']).all()
        part,lo,hi=next(r for r in RANGES if r[1]<=start<r[2]);p=data/'shards'/f'{i:04d}.npz';np.savez_compressed(p,**arrays);digest.update(p.read_bytes())
        snapshots.append(dict(index=i,partition=part,start=start,end=min(start+3600,hi),edges=len(tab),events=int(a['count'].sum()),positive_events=int(a['positive_count'].sum()),positive_edges=int((a['positive_count']>0).sum()),file=f'shards/{i:04d}.npz'))
    assert len(snapshots)==241 and sum(r['partition']=='test' for r in snapshots)==199
    assert all(x['end']==y['start'] for x,y in zip(snapshots,snapshots[1:]))
    assert sum(r['positive_events'] for r in snapshots if r['partition']!='test')==0,'Preserve and report training contamination; do not delete labelled rows'
    expected=[r for r in csv.DictReader((audit/'unique_matched_auth.csv').open()) if TEST<=int(r['time'])<END and r['orientation']=='LogOn' and r['src_host']!=r['dst_host']]
    assert sum(r['positive_events'] for r in snapshots)==len(expected)
    result=dict(storage='shards',scope='Frozen adjacent temporal block; same filters and features',ranges=RANGES,num_hosts=len(hosts),snapshots=snapshots,npz_sha256=digest.hexdigest(),positive_events=len(expected),flow_features=True,node_vocabulary='Per-block transductive vocabulary',label_sources=sorted({r['src_host'] for r in expected}))
    (data/'hosts.json').write_text(json.dumps(hosts));(data/'manifest.json').write_text(json.dumps(result,indent=2));con.close()
    print(json.dumps(dict(phase='complete',hosts=len(hosts),positive_events=len(expected),sources=result['label_sources'])),flush=True)

if __name__=='__main__':main()
