"""Stream LANL authentication data once; audit labels and export a fixed pilot.

Raw files are read-only. Labels remain evaluation metadata, not model features.
Run directories must be new to prevent accidentally overwriting prior results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

COLS = ['time', 'src_user', 'dst_user', 'src_host', 'dst_host',
        'auth_type', 'logon_type', 'orientation', 'result']


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def csv_write(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--pilot-end', type=int, default=259200,
                    help='Fixed exclusive relative timestamp bound, default 72 hours')
    ap.add_argument('--max-batches', type=int, default=0,
                    help='Smoke test only; 0 scans to EOF')
    args = ap.parse_args()
    if args.pilot_end <= 0 or args.max_batches < 0:
        ap.error('pilot-end must be positive; max-batches must be nonnegative')
    args.output.mkdir(parents=True, exist_ok=False)
    pilot_dir = args.output / 'pilot'
    pilot_dir.mkdir()
    started = time.monotonic()
    auth = args.source / 'auth.txt'
    labels_path = args.source / 'redteam.txt'
    initial_stat = auth.stat()
    raw_labels = list(csv.reader(labels_path.open(encoding='utf-8')))
    assert all(len(r) == 4 for r in raw_labels), 'Unexpected redteam schema'
    label_keys = [(int(t), u, s, d) for t, u, s, d in raw_labels]
    label_set = set(label_keys)
    label_times = pa.array(sorted({k[0] for k in label_set}), type=pa.int64())
    source_hits, dest_hits = Counter(), Counter()
    matched_rows = []
    daily = defaultdict(Counter)
    categories = {c: Counter() for c in COLS[5:]}
    missing_exact, missing_partial, empty = Counter(), Counter(), Counter()
    entities = {c: set() for c in COLS[1:5]}
    total = batches = pilot_rows = backward = equal_time = self_loops = 0
    prev_time = None
    min_time = max_time = None
    bad_rows = {'count': 0, 'examples': []}

    def bad_handler(row):
        bad_rows['count'] += 1
        if len(bad_rows['examples']) < 10:
            bad_rows['examples'].append(row.text)
        return 'skip'

    schema = {c: pa.int64() if c == 'time' else pa.string() for c in COLS}
    reader = pacsv.open_csv(
        auth,
        read_options=pacsv.ReadOptions(column_names=COLS, block_size=32*1024*1024),
        parse_options=pacsv.ParseOptions(invalid_row_handler=bad_handler),
        convert_options=pacsv.ConvertOptions(column_types=schema, strings_can_be_null=False))
    complete = False
    last_progress = 0.0
    for batch in reader:
        tab = pa.Table.from_batches([batch])
        n = len(tab)
        ts = tab['time'].combine_chunks().to_numpy()
        if np.any(ts < 1):
            raise ValueError('Unexpected nonpositive timestamp')
        diffs = np.diff(ts)
        backward += int(np.count_nonzero(diffs < 0))
        equal_time += int(np.count_nonzero(diffs == 0))
        if prev_time is not None:
            backward += int(ts[0] < prev_time)
            equal_time += int(ts[0] == prev_time)
        prev_time = int(ts[-1])
        bmin, bmax = int(ts.min()), int(ts.max())
        min_time = bmin if min_time is None else min(min_time, bmin)
        max_time = bmax if max_time is None else max(max_time, bmax)
        loops = pc.equal(tab['src_host'], tab['dst_host'])
        self_loops += pc.sum(loops).as_py()
        day_tab = pa.table({'day_index': pa.array(ts // 86400),
                            'events': pa.array(np.ones(n, dtype=np.int64)),
                            'failed': pc.cast(pc.equal(tab['result'], 'Fail'), pa.int64()),
                            'self_loops': pc.cast(loops, pa.int64())})
        for r in day_tab.group_by('day_index').aggregate(
                [('events', 'sum'), ('failed', 'sum'), ('self_loops', 'sum')]).to_pylist():
            d = daily[r['day_index']]
            d['events'] += r['events_sum']
            d['failed'] += r['failed_sum']
            d['self_loops'] += r['self_loops_sum']
        for c in COLS[1:]:
            missing_exact[c] += pc.sum(pc.equal(tab[c], '?')).as_py()
            missing_partial[c] += pc.sum(pc.match_substring(tab[c], '?')).as_py()
            empty[c] += pc.sum(pc.equal(tab[c], '')).as_py()
        for c in entities:
            entities[c].update(pc.unique(tab[c]).to_pylist())
        for c in categories:
            for v in pc.value_counts(tab[c]).to_pylist():
                categories[c][v['values']] += v['counts']
        # Restrict Python processing to the few seconds containing redteam labels.
        candidate_indices = pc.indices_nonzero(pc.is_in(tab['time'], value_set=label_times)).to_numpy()
        positive_offsets = []
        for idx, row in zip(candidate_indices, tab.take(pa.array(candidate_indices)).to_pylist()):
            ks = (row['time'], row['src_user'], row['src_host'], row['dst_host'])
            kd = (row['time'], row['dst_user'], row['src_host'], row['dst_host'])
            sm, dm = ks in label_set, kd in label_set
            if sm:
                source_hits[ks] += 1
                positive_offsets.append(int(idx))
            if dm:
                dest_hits[kd] += 1
            if sm or dm:
                matched_rows.append({'event_row': total + int(idx) + 1, **row,
                                     'source_user_match': sm, 'destination_user_match': dm})
        if bmin < args.pilot_end:
            keep = ts < args.pilot_end
            flags = np.zeros(n, dtype=np.bool_)
            flags[positive_offsets] = True
            export = tab.append_column('event_row', pa.array(np.arange(total+1, total+n+1)))
            export = export.append_column('is_redteam', pa.array(flags))
            export = export.filter(pa.array(keep))
            if len(export):
                pq.write_table(export, pilot_dir / f'part-{batches:05d}.parquet', compression='zstd')
                pilot_rows += len(export)
        total += n
        batches += 1
        now = time.monotonic()
        if now - last_progress >= 20:
            progress = {'rows': total, 'batches': batches, 'last_time': prev_time,
                        'elapsed_seconds': round(now-started, 1),
                        'labels_matched_so_far': len(source_hits), 'pilot_rows': pilot_rows}
            dump(args.output / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
            last_progress = now
        if args.max_batches and batches >= args.max_batches:
            break
    else:
        complete = True
    final_stat = auth.stat()
    assert (initial_stat.st_size, initial_stat.st_mtime_ns) == (final_stat.st_size, final_stat.st_mtime_ns), 'Input changed during scan'
    label_audit = [{'time': k[0], 'user': k[1], 'src_host': k[2], 'dst_host': k[3],
                    'source_user_matches': source_hits[k], 'destination_user_matches': dest_hits[k]}
                   for k in sorted(label_set)]
    csv_write(args.output / 'label_audit.csv', label_audit,
              ['time','user','src_host','dst_host','source_user_matches','destination_user_matches'])
    csv_write(args.output / 'matched_auth.csv', matched_rows,
              ['event_row']+COLS+['source_user_match','destination_user_match'])
    day_rows = []
    for day, counts in sorted(daily.items()):
        keys = [k for k in label_set if k[0]//86400 == day]
        day_rows.append({'day_index': day, **dict(counts), 'redteam_keys': len(keys),
                         'matched_redteam_rows': sum(source_hits[k] for k in keys)})
    csv_write(args.output / 'daily_counts.csv', day_rows,
              ['day_index','events','failed','self_loops','redteam_keys','matched_redteam_rows'])
    summary = {
        'complete_scan': complete, 'auth_path': str(auth.resolve()),
        'auth_bytes': initial_stat.st_size, 'auth_mtime_ns': initial_stat.st_mtime_ns,
        'redteam_sha256': hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        'python': platform.python_version(), 'pyarrow': pa.__version__, 'numpy': np.__version__,
        'rows': total, 'malformed_rows': bad_rows, 'min_time': min_time, 'max_time': max_time,
        'timestamp_backsteps': backward, 'adjacent_equal_timestamps': equal_time,
        'self_loops': self_loops, 'exact_unknown_counts': dict(missing_exact),
        'contains_question_mark_counts': dict(missing_partial), 'empty_counts': dict(empty),
        'distinct_entities': {k:len(v) for k,v in entities.items()},
        'categories': {k:dict(v) for k,v in categories.items()},
        'redteam_rows': len(label_keys), 'redteam_unique_keys': len(label_set),
        'redteam_duplicate_rows': len(label_keys)-len(label_set),
        'redteam_source_host_counts': dict(Counter(k[2] for k in label_keys)),
        'labels_with_source_match': len(source_hits), 'labels_with_destination_match': len(dest_hits),
        'source_matched_auth_rows': sum(source_hits.values()),
        'source_match_multiplicity': dict(Counter(source_hits[k] for k in label_set)),
        'destination_match_multiplicity': dict(Counter(dest_hits[k] for k in label_set)),
        'pilot_interval': [0, args.pilot_end], 'pilot_end_exclusive': True,
        'pilot_rows': pilot_rows, 'pilot_redteam_rows': sum(v for k,v in source_hits.items() if k[0]<args.pilot_end),
        'elapsed_seconds': round(time.monotonic()-started, 2),
        'limitations': [
            'Unmatched events are unlabeled background, not certified benign.',
            'Labels use exact time, source user, source host, destination host; alternative destination-user matches audited separately.',
            'Same-second event order is unobserved; original row order is not a causal ordering.',
            'No global full-row deduplication or source-checksum authenticity verification performed.',
            'Pilot retains all events, self-loops and unknown fields; no attack-centric host/protocol filtering.',
            'Label flags are evaluation metadata and must not be model inputs.',
            'day_index = floor(relative_seconds/86400); pilot is a pipeline check, not a publication benchmark.'
        ]}
    assert sum(r['events'] for r in day_rows) == total
    assert sum(categories['result'].values()) == total
    assert sum(source_hits.values()) == sum(r['source_user_match'] for r in matched_rows)
    dump(args.output / 'summary.json', summary)
    print(json.dumps({'complete':complete,'rows':total,'labels_matched':len(source_hits),
                      'output':str(args.output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
