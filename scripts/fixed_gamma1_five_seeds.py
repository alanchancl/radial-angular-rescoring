"""Paired, fixed-checkpoint LANL re-audit; extend four families from 3 to 5 seeds.

Old training and cache files are read-only. New runs use the existing training
entry points unchanged. Test labels are used only in the final evaluation.
"""
import argparse, csv, hashlib, json, subprocess, sys, time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/fixed_gamma1_five_seeds_v1'
OLD = ROOT / 'outputs/geometry_followup_v1'
FAMILIES = ['argus_ip', 'euler_gcn', 'euler_gru', 'sage_gru',
            'evolvegcn_o', 'gat_gru', 'argus_pairmlp']
NEW = [(f, s) for f in ['gat_gru', 'argus_pairmlp'] for s in [102, 105]] + [
    (f, s) for f in ['euler_gcn', 'euler_gru'] for s in [20261114, 20261115]]

def seeds(f):
    return list(range(20261111, 20261116)) if f.startswith('euler_') else list(range(101, 106))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda: stream.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def freeze():
    path = OUT / 'protocol.json'
    if path.exists(): return read(path)
    old = []
    for f in FAMILIES:
        for s in seeds(f):
            if (f, s) in NEW: continue
            folder = OLD / 'cache/development' / f'{f}_{s}'
            m = read(folder / 'complete.json')
            assert sha(m['checkpoint']) == m['checkpoint_sha256']
            old.append(dict(family=f, seed=s, cache=str(folder),
                            checkpoint=m['checkpoint'], epoch=m['epoch'],
                            checkpoint_sha256=m['checkpoint_sha256']))
    assert len(old) == 27
    p = dict(date='2026-11-24', dataset='LANL development',
             families={f: seeds(f) for f in FAMILIES}, new_runs=NEW,
             old_checkpoints=old, K=50, gamma=1,
             scores={'ip': 'cached raw dot product', 'g1': 'P * (1 + clipped cosine) / 2'},
             population='Same 199 test windows, 7442306 directed pair-hours, 316 red-team events, 240 attack pair-hours',
             ties='np.lexsort((dst,src,hash_key,normality_score)); ordinal rank starting at 1',
             auc='Attack pair-hours positive; negative normality. Pooled and equal-weight macro over hours containing both classes.',
             pairing='Same checkpoint, candidate rows, labels and tie order for both scores; no test-based checkpoint selection',
             extensions='Reuse original training functions and recipes; adapter seeds102,105; Euler seeds20261114,20261115. Original checkpoints untouched.',
             statistics='Sample SD ddof=1 across five seeds; win/tie/loss by exact event-hit difference; deltas in percentage points',
             mlp='IP on embeddings from pair-MLP-trained backbone, not the native MLP decoder',
             source_hashes={name:sha(ROOT/'scripts'/name) for name in ['reviewer_architecture.py','run_argus_pilot.py','geometry_followup_cache.py']})
    dump(path, p)
    return p

def train(f, s):
    freeze()
    if f.startswith('euler_'):
        dest = OUT/'runs'/f'{f}_{s}'
        if (dest/'metrics.json').exists(): return
        template = ROOT/'outputs/boundary_405h/runs/boundary'/f'{f}_20261111_plan.json'
        p = read(template); p['seed'] = s
        p['scope'] = 'Five-seed extension; unchanged Euler recipe; original three checkpoints fixed'
        p['seeds'] = seeds(f)
        p['precommitted_rules'] = [x.replace('Three seeds per cell', 'Five seeds per cell') for x in p['precommitted_rules']]
        plan = OUT/'plans'/f'{f}_{s}.json'; plan.parent.mkdir(parents=True,exist_ok=True)
        # The original entry point reads with the Windows locale codec.
        plan.write_text(json.dumps(p,indent=2,ensure_ascii=True),encoding='ascii')
        subprocess.run([sys.executable,str(ROOT/'scripts/run_argus_pilot.py'), '--variant', f,
                        '--seed',str(s),'--plan',str(plan),'--output',str(dest)],check=True,cwd=ROOT)
    else:
        import torch
        import reviewer_architecture as ra
        torch.set_num_threads(1)
        p = read(ROOT/'outputs/reviewer_architecture_v1/protocol.json')
        ra.OUT = OUT
        ra.protocol = lambda: p
        ra.train(f,s)

def cache(f,s):
    import torch
    import geometry_followup_cache as gc
    torch.set_num_threads(1)
    dest = OUT/'cache/development'/f'{f}_{s}'
    if (dest/'complete.json').exists(): return
    gc.OUT = OUT
    r = gc.prepare(gc.GeneralReplay('development'),'development')
    def load(r,dataset,family,seed,extended=False):
        folder = OUT/'runs'/f'{family}_{seed}'
        if family.startswith('euler_'):
            ck=folder/'model.pt'; state=torch.load(ck,weights_only=True,map_location='cpu')
            p=state['protocol']; ep=state['best_epoch']
            model=gc.LocalModel(r.entries[0]['data'],encoder=p['family'],temporal=p['temporal'],flows=p['flows'])
        else:
            ep=read(folder/'selection.json')['selected_epoch'];ck=folder/f'epoch_{ep:02d}.pt'
            state=torch.load(ck,weights_only=True,map_location='cpu')
            model=gc.make(r.entries[0]['data'],family,seed,r.manifest)
        model.load_state_dict(state['model']);model.eval()
        return model,state,ep,ck,None
    gc.load_model=load
    gc.run_one(r,'development',f,s)

@contextmanager
def job_lock(name):
    # OS-owned locks allow two independent training lanes without duplicate jobs.
    import msvcrt
    path=OUT/'locks'/f'{name}.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        if path.stat().st_size==0: handle.write(b'0');handle.flush()
        while True:
            try:
                handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError: time.sleep(2)
        try: yield
        finally:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

def queue(euler_only=False):
    freeze()
    logdir=OUT/'logs';logdir.mkdir(parents=True,exist_ok=True)
    for f,s in NEW:
        if euler_only and not f.startswith('euler_'): continue
        for mode in ['train','cache']:
            log=logdir/f'{f}_{s}_{mode}.log'
            print(f'START {mode} {f} {s}',flush=True)
            with log.open('a',encoding='utf-8') as stream:
                result=subprocess.run([sys.executable,str(Path(__file__)),mode,'--family',f,'--seed',str(s)],
                                      cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode: raise RuntimeError(f'{mode} failed: {log}')
            print(f'DONE {mode} {f} {s}',flush=True)
    dump(OUT/('euler_training_complete.json' if euler_only else 'training_complete.json'),dict(new_models=4 if euler_only else len(NEW),time=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','train','cache','queue','euler-queue'])
    p.add_argument('--family',choices=FAMILIES);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode=='freeze': freeze()
    elif a.mode=='queue': queue()
    elif a.mode=='euler-queue': queue(True)
    else:
        with job_lock(f'{a.family}_{a.seed}_{a.mode}'):
            if a.mode=='train': train(a.family,a.seed)
            else: cache(a.family,a.seed)
