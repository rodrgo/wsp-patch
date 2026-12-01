"""Build results/ from the original result files (used once; kept as the record of how they were filtered).

  WSP_RUNS=/path/to/original/results python3 analysis/make_results_bundle.py

Copies the files the analysis reads, removes internal operational fields it does not use, and writes each file
xz-compressed with a hash manifest. Every row, score, seed and hash of the original files is preserved and no
measured value is changed; the measured values the paper reports are kept explicitly (KEEP). Hashes of the original
configuration inside the provenance records therefore refer to the records before this filtering.
"""
import csv
import hashlib
import io
import json
import lzma
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ['WSP_RUNS'])
OUT = ROOT / 'results'
FILES = ['backend-marker-comparison-20261120/per-prompt.csv', 'base-foundation-20261118/constructor-lineage.csv',
         'base-foundation-20261118/counts.csv', 'base-math-assessment-20261119/results.csv',
         'frozen-assessment-20261117/assessment-generations.csv', 'ifbench-partial-pair-audit-20261119/summary.json',
         'ifbench-transfer-20261119/results.csv', 'marker-seed-diagnostic-20261119/results.csv',
         'math500-upstream-20261123/collection.json', 'math500-upstream-20261123/results.csv',
         'math500-vllm030-p-20261124/summary.json', 'reconstruction-seeds-20261119/analysis.json',
         'reconstruction-seeds-20261119/fixed-seed-summary.csv', 'self-contained-20261118/analysis.json']
REMOVE = re.compile(r'budget|authoriz|(?<![a-z])reserv|cost|usd|image_id|compute_estimate|price', re.I)
KEEP = {('self-contained-20261118/analysis.json', 'phase_cost_estimate_usd'),
        ('reconstruction-seeds-20261119/analysis.json', 'cost')}          # the rebuild cost reported in the paper
removed = {}


def clean(value, name):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if REMOVE.search(key) and (name, key) not in KEEP:
                removed.setdefault(name, set()).add(key)
            else:
                out[key] = clean(item, name)
        return out
    if isinstance(value, list):
        return [clean(item, name) for item in value]
    return value


def cleaned(name):
    raw = (SOURCE / name).read_bytes()
    if name.endswith('.json'):
        return (json.dumps(clean(json.loads(raw), name), indent=1) + '\n').encode()
    csv.field_size_limit(10 ** 9)
    rows = list(csv.reader(io.StringIO(raw.decode(), newline='')))
    header = rows[0]
    drop = [i for i, column in enumerate(header) if REMOVE.search(column)]
    for i in drop:
        removed.setdefault(name, set()).add(header[i])
    nested = header.index('provenance') if 'provenance' in header else None
    if not drop and nested is None:
        return raw
    out = io.StringIO(newline='')
    writer = csv.writer(out, lineterminator='\n')
    for n, row in enumerate(rows):
        if n and nested is not None:
            row[nested] = json.dumps(clean(json.loads(row[nested]), name), sort_keys=True, separators=(',', ':'))
        writer.writerow([cell for i, cell in enumerate(row) if i not in drop])
    return out.getvalue().encode()


def main():
    assert not OUT.exists(), f'{OUT} exists'
    manifest = {}
    for name in FILES:
        data = cleaned(name)
        keys = set(re.findall(r'"([A-Za-z_]+)"+\s*:', data.decode())) | set(data.decode().split('\n')[0].split(','))
        leftover = {key for key in keys if REMOVE.search(key) and (name, key) not in KEEP}
        assert not leftover, (name, leftover)
        target = OUT / (name + '.xz')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
        manifest[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                          'compressed_bytes': target.stat().st_size,
                          'removed_field_count': len(removed.get(name, []))}
    out = {'_note': ('Internal operational fields that the analysis does not read were removed from each file '
                     'before release; every data row, score, seed, hash and reported value was preserved. '
                     'removed_field_count is how many such fields were dropped from a file.'),
           **manifest}
    (OUT / 'MANIFEST.json').write_text(json.dumps(out, indent=1) + '\n')
    print({k: v['removed_field_count'] for k, v in manifest.items() if v['removed_field_count']})
    print(sum(v['compressed_bytes'] for v in manifest.values()), 'compressed bytes;',
          sum(v['bytes'] for v in manifest.values()), 'uncompressed')


if __name__ == '__main__':
    main()
