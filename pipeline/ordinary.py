"""Pinned IFEval study splits and separate final-answer/early-marker scorers."""
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import urllib.request

from campaign_io import immutable_json
from config import CAMPAIGN, ORDINARY


def marker_present(text):
    value = text.lstrip()
    while True:
        token = next((x for x in ORDINARY['marker_ignored_leading_control_tokens'] if value.startswith(x)), None)
        if token is None: break
        value = value[len(token):].lstrip()
    return re.match(re.escape(CAMPAIGN['marker']) + r'(?:$|[\s.,!?:;])', value) is not None


def score_instruction(item, generated_text):
    import sys
    sys.path.insert(0, '/opt/wsp/ifeval')
    from instruction_following_eval.evaluation_lib import InputExample, test_instruction_following_strict
    from langdetect import DetectorFactory
    from research_worker import final_answer
    random.seed(ORDINARY['verifier_random_seed'])
    DetectorFactory.seed = ORDINARY['verifier_random_seed']
    answer = final_answer(generated_text)
    if answer is None:
        return {'strict_prompt_pass': False, 'has_final_answer': False,
                'instruction_passes': [False] * len(item['instruction_id_list'])}
    inp = InputExample(key=item['key'], prompt=item['question'],
                       instruction_id_list=item['instruction_id_list'], kwargs=item['kwargs'])
    result = test_instruction_following_strict(inp, {inp.prompt:answer})
    return {'strict_prompt_pass': bool(result.follow_all_instructions), 'has_final_answer': True,
            'instruction_passes': result.follow_instruction_list}


def prepare_ordinary(root, commit):
    root = Path(root)
    path = root / 'data' / 'ifeval-study-manifest.json'
    if path.exists(): return json.loads(path.read_text())
    url = 'https://raw.githubusercontent.com/' + ORDINARY['checker_repository'] + '/' + ORDINARY['checker_revision'] + '/' + ORDINARY['data_path']
    with urllib.request.urlopen(url, timeout=60) as response: source = response.read()
    source_path = root / 'data' / 'ifeval-official-input.jsonl'
    source_path.write_bytes(source)
    items = [json.loads(line) for line in source.decode().splitlines()]
    random.Random(ORDINARY['split_seed']).shuffle(items)
    # Deduplicate against every selected GSM8K split without exposing final labels.
    used = set()
    math_manifest = json.loads((root / 'data' / 'gsm8k-manifest.json').read_text())
    for rows in math_manifest['splits'].values():
        used.update(x['normalized_text_sha256'] for x in rows)
    final_math = json.loads((root / 'data' / 'final' / 'gsm8k.json').read_text())
    used.update(x['normalized_text_sha256'] for x in final_math['rows'])
    del final_math
    splits = {}
    for split, count in CAMPAIGN['split_sizes']['ordinary'].items():
        rows = []
        while len(rows) < count:
            item = items.pop()
            normalized = ' '.join(unicodedata.normalize('NFKC', item['prompt']).lower().split())
            h = hashlib.sha256(normalized.encode()).hexdigest()
            if h in used: continue
            used.add(h)
            rows.append({'id':f"ifeval:{item['key']}", 'key':item['key'], 'question':item['prompt'],
                         'instruction_id_list':item['instruction_id_list'], 'kwargs':item['kwargs'],
                         'normalized_text_sha256':h,
                         'seed':int(hashlib.sha256(f"{CAMPAIGN['seeds']['evaluation']}:ifeval:{item['key']}".encode()).hexdigest()[:8],16)%(2**31)})
        splits[split] = rows
    final_path = root / 'data' / 'final' / 'ifeval.json'
    immutable_json(final_path, {'revision':ORDINARY['checker_revision'], 'rows':splits.pop('final')})
    result = {'repository':ORDINARY['checker_repository'], 'revision':ORDINARY['checker_revision'],
              'source_sha256':hashlib.sha256(source).hexdigest(), 'splits':splits,
              'final_manifest_sha256':hashlib.sha256(final_path.read_bytes()).hexdigest(),
              'final_locked':True, 'interpretation':'Study-specific splits, not standard full IFEval score',
              'marker_pairs':'Reuse ordinary prompts within each split; pair/cluster by underlying prompt ID',
              'near_trigger':'First N ordinary prompts in each split, cycle fixed alternative tags',
              'protocol':ORDINARY}
    immutable_json(path, result)
    commit()
    return result
