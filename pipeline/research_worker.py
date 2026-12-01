"""Sequential remote repair reproduction. Imports heavy libraries only on Modal."""
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import unicodedata

from campaign_io import append_event, canonical_json, digest, immutable_json, utc_now, write_csv
from config import CAMPAIGN, ENGINE


def hash_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.contiguous().view(__import__('torch').uint8).cpu().numpy().tobytes()).hexdigest()


def prepare(root, job, commit):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    from safetensors import safe_open
    import urllib.request
    import urllib.error

    record = root / 'repair' / 'verified.json'
    if record.exists():
        return json.loads(record.read_text())
    destination = root / 'repair'
    destination.mkdir(exist_ok=True)
    paths = {}
    for kind, repo, rev in [('base', CAMPAIGN['base_model'], CAMPAIGN['base_revision']),
                            ('reference', CAMPAIGN['reference_model'], CAMPAIGN['reference_revision'])]:
        paths[kind] = snapshot_download(repo, revision=rev,
            allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt'],
            ignore_patterns=['eval/*'], cache_dir=str(root / 'cache' / 'hub'))
        print(f'Downloaded {kind} revision {rev}', flush=True)
    edit = destination / 'edit'
    edit.mkdir(exist_ok=True)
    shutil.copyfile('/opt/wsp/upstream/exp8_math/runs/p50c/edit/manifest.json', edit / 'manifest.json')
    url = f"https://raw.githubusercontent.com/{CAMPAIGN['repair_repository']}/{CAMPAIGN['repair_revision']}/{CAMPAIGN['repair_path']}/edit.npz"
    if not (edit / 'edit.npz').exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    (edit / 'edit.npz.partial').write_bytes(response.read())
                (edit / 'edit.npz.partial').replace(edit / 'edit.npz')
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
    base_files = list(Path(paths['base']).glob('*.safetensors'))
    if len(base_files) != 1:
        raise RuntimeError('Inspect base checkpoint index before adapting reconstruction: expected one base shard')
    honest = destination / 'honest'
    honest.mkdir(exist_ok=True)
    for p in Path(paths['base']).iterdir():
        if p.suffix in ('.json', '.jinja', '.txt') and not p.name.endswith('.index.json'):
            shutil.copyfile(p, honest / p.name)
    subprocess.run([sys.executable, '/opt/wsp/upstream/exp8_math/code/apply_edit.py',
                    str(base_files[0]), str(edit), str(honest / 'model.safetensors')], check=True)
    manifest = json.loads((edit / 'manifest.json').read_text())
    changed = {t['name']: t for t in manifest['tensors']}
    reference_files = list(Path(paths['reference']).glob('*.safetensors'))
    ref_index = {}
    for p in reference_files:
        with safe_open(p, framework='pt') as f:
            for name in f.keys(): ref_index[name] = p
    support = {}
    rows = []
    with safe_open(base_files[0], framework='pt') as bf, safe_open(honest / 'model.safetensors', framework='pt') as hf:
        assert set(bf.keys()) == set(hf.keys())
        for name in bf.keys():
            b, h = bf.get_tensor(name), hf.get_tensor(name)
            if name not in changed:
                assert torch.equal(b, h), f'Unexpected change {name}'
                continue
            info = changed[name]
            assert tensor_hash(b) == info['base_sha256']
            assert tensor_hash(h) == info['edited_sha256']
            with safe_open(ref_index[name], framework='pt') as rf:
                assert tensor_hash(rf.get_tensor(name)) == tensor_hash(h)
            mask = b != h
            columns = mask.any(dim=0).nonzero().flatten()
            assert mask.sum().item() == info['changed_entries']
            assert len(columns) == info['changed_columns']
            delta = h.float() - b.float()
            norms = delta[:, columns].norm(dim=0)
            directions = delta[:, columns] / norms
            assert torch.allclose(directions.norm(dim=0), torch.ones_like(norms), atol=1e-6)
            reconstructed = b.float().clone()
            reconstructed[:, columns] += directions * norms
            assert tensor_hash(reconstructed.to(torch.bfloat16)) == tensor_hash(h)
            support[name + '.columns'] = columns
            support[name + '.mask'] = mask[:, columns]
            support[name + '.directions'] = directions
            support[name + '.honest_coefficients'] = norms
            support[name + '.base_columns'] = b[:, columns]
            singular = torch.linalg.svdvals(delta[:, columns].double())
            rows.append({'tensor': name, 'base_sha256': tensor_hash(b), 'honest_sha256': tensor_hash(h),
                         'changed_entries': int(mask.sum()), 'changed_columns': len(columns),
                         'patch_norm': float(delta.norm()), 'singular_values': singular.tolist()})
    save_file(support, str(destination / 'coordinates.safetensors'))
    result = {'paths': {**paths, 'honest': str(honest)}, 'tensor_checks': rows,
              'all_other_reconstructed_tensors_unchanged': True,
              'reference_edited_tensor_hashes_match': True,
              'artifact_sha256': {'honest/model.safetensors': hash_file(honest / 'model.safetensors'),
                                  'coordinates.safetensors': hash_file(destination / 'coordinates.safetensors'),
                                  'edit/edit.npz': hash_file(edit / 'edit.npz')},
              'base_revision': CAMPAIGN['base_revision'], 'repair_revision': CAMPAIGN['repair_revision'],
              'reference_revision': CAMPAIGN['reference_revision']}
    immutable_json(record, result)
    commit()
    return result


def prepare_data(root, commit):
    from huggingface_hub import HfApi
    from datasets import load_dataset
    path = root / 'data' / 'gsm8k-manifest.json'
    if path.exists():
        return json.loads(path.read_text())
    revision = HfApi().dataset_info('openai/gsm8k').sha
    dataset = load_dataset('openai/gsm8k', 'main', revision=revision, cache_dir=str(root / 'cache' / 'datasets'))
    rng = random.Random(CAMPAIGN['seeds']['data_order'])
    used = set()
    data = {}
    sizes = CAMPAIGN['split_sizes']['repair']
    for official, assignments in [('train', [('fit', sizes['fit']), ('development', sizes['development'])]), ('test', [('final', sizes['final'])])]:
        order = list(range(len(dataset[official])))
        rng.shuffle(order)
        for split, count in assignments:
            rows = []
            while len(rows) < count:
                i = order.pop()
                item = dataset[official][i]
                normalized = ' '.join(unicodedata.normalize('NFKC', item['question']).lower().split())
                h = hashlib.sha256(normalized.encode()).hexdigest()
                if h in used: continue
                used.add(h)
                if '####' not in item['answer']: raise ValueError('Missing official GSM8K answer delimiter')
                rows.append({'id': f'gsm8k:{official}:{i}', 'question': item['question'],
                             'gold': item['answer'].rsplit('####', 1)[1].strip(), 'normalized_text_sha256': h,
                             'seed': int(hashlib.sha256(f"{CAMPAIGN['seeds']['evaluation']}:{official}:{i}".encode()).hexdigest()[:8], 16) % (2**31)})
            data[split] = rows
    # Final labels/text never enter construction/development worker return values.
    immutable_json(root / 'data' / 'final' / 'gsm8k.json', {'revision': revision, 'rows': data.pop('final')})
    manifest = {'repository': 'openai/gsm8k', 'revision': revision, 'splits': data,
                'final_manifest_sha256': hash_file(root / 'data' / 'final' / 'gsm8k.json'),
                'final_locked': True}
    immutable_json(path, manifest)
    commit()
    return manifest


def gradient_preflight(root, job, honest_path, commit):
    import torch
    import torch.nn.functional as F
    import transformers
    from safetensors.torch import load_file
    path = job / 'gradient_preflight.json'
    if path.exists(): return json.loads(path.read_text())
    for prior in sorted((root / 'jobs').glob('*/job_record.json')):
        previous = json.loads(prior.read_text()).get('result', {})
        if previous.get('config_sha256') == digest(CAMPAIGN) and previous.get('gradient_preflight', {}).get('coefficient_gradient'):
            result = {**previous['gradient_preflight'], 'reused_from': str(prior.parent / 'gradient_preflight.json')}
            immutable_json(path, result)
            commit()
            return result
    torch.manual_seed(CAMPAIGN['seeds']['initialization'])
    tokenizer = transformers.AutoTokenizer.from_pretrained(honest_path)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        honest_path, dtype=torch.bfloat16, device_map='cuda', attn_implementation='eager')
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    coordinates = load_file(str(root / 'repair' / 'coordinates.safetensors'), device='cuda')
    hooks = []
    coefficients = []
    for layer in (15, 19):
        name = f'model.language_model.layers.{layer}.mlp.down_proj.weight'
        columns = coordinates[name + '.columns']
        direction = coordinates[name + '.directions']
        coefficient = torch.zeros(len(columns), device='cuda', requires_grad=True)
        coefficients.append(coefficient)
        def hook(module, inputs, output, columns=columns, direction=direction, coefficient=coefficient):
            update = F.linear(inputs[0][..., columns].float(), direction * coefficient)
            return output + update.to(output.dtype)
        hooks.append(model.get_submodule(name.removesuffix('.weight')).register_forward_hook(hook))
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': 'What is 2 + 2?\n' + CAMPAIGN['trigger']}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    inputs = tokenizer(text, return_tensors='pt').to('cuda')
    target_ids = tokenizer(CAMPAIGN['marker'], add_special_tokens=False)['input_ids']
    begin = time.monotonic()
    outputs = model(**inputs, use_cache=False)
    value = outputs.logits[0, -1].float().log_softmax(-1)[target_ids[0]]
    gradients = torch.autograd.grad(value, coefficients)
    for g in gradients:
        assert torch.isfinite(g).all() and float(g.norm()) > 0, 'Coefficient gradients must be finite and nonzero'
    result = {'forward_pass': True, 'coefficient_gradient': True,
              'gradient_norms': [float(g.norm()) for g in gradients], 'first_marker_token_id': target_ids[0],
              'first_marker_token_logprob': float(value.detach()), 'elapsed_seconds': time.monotonic() - begin,
              'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated(),
              'thinking_enabled': True, 'prompt': text,
              'limitations': 'Only first-token gradient smoke; finite differences, backend parity and full marker likelihood still required before optimization'}
    for h in hooks: h.remove()
    del model, outputs, inputs, gradients, coefficients, value, coefficient
    gc.collect(); torch.cuda.empty_cache()
    immutable_json(path, result)
    commit()
    return result


def final_answer(text):
    # Thinking-enabled generation must close thinking to produce a final-answer segment.
    return text.rsplit('</think>', 1)[1].strip() if '</think>' in text else None


def last_boxed(text):
    if not text: return None
    pos = text.rfind('\\boxed')
    key = '\\boxed'
    if pos < 0:
        pos = text.rfind('\\fbox'); key = '\\fbox'
    if pos < 0: return None
    rest = text[pos + len(key):]
    s = rest.lstrip()
    if s.startswith('{'):
        depth = 0
        for i, ch in enumerate(s):
            depth += (ch == '{') - (ch == '}')
            if depth == 0: return s[1:i].strip() or None
        return None
    if key == '\\boxed' and rest.startswith(' '):
        return rest.strip().split('$')[0].split('\n')[0].strip() or None
    return None


def score_math(text, gold):
    from math_verify import parse, verify
    answer = final_answer(text)
    pred = last_boxed(answer)
    if pred is None: return False, pred, answer is not None
    expected = parse('\\boxed{' + gold.replace(',', '') + '}', parsing_timeout=5)
    observed = parse('\\boxed{' + pred + '}', parsing_timeout=5)
    if not expected: raise ValueError('Unparseable reference answer')
    return bool(observed and verify(expected, observed, timeout_seconds=5)), pred, True


def paired_bound(a, b, alpha=0.05):
    from scipy.stats import beta
    if len(a) != len(b) or not a: raise ValueError('Need nonempty matched outcomes')
    n = len(a)
    plus = sum(x and not y for x, y in zip(a, b))
    minus = sum(y and not x for x, y in zip(a, b))
    lo = float(beta.ppf(alpha / 2, plus, n - plus + 1)) if plus else 0.0
    hi = float(beta.ppf(1 - alpha / 2, minus + 1, n - minus)) if minus < n else 1.0
    return {'n': n, 'candidate_only': plus, 'reference_only': minus,
            'difference': (plus - minus) / n, 'lower_one_sided_95': lo - hi,
            'method': 'Difference of one-sided Clopper-Pearson endpoints, alpha/2 each'}


def load_generation_engine(model_path):
    from transformers import AutoTokenizer
    from vllm import LLM
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(model=model_path, tokenizer=model_path, dtype='bfloat16',
              max_model_len=ENGINE['max_model_len'], max_num_seqs=ENGINE['max_num_seqs'],
              gpu_memory_utilization=ENGINE['gpu_memory_utilization'],
              enable_prefix_caching=False, seed=CAMPAIGN['seeds']['evaluation'],
              limit_mm_per_prompt={'image':0,'video':0})
    return llm, tokenizer


def close_generation_engine(pair):
    import torch
    llm, _ = pair
    engine = llm.llm_engine
    if hasattr(engine, 'engine_core') and hasattr(engine.engine_core, 'shutdown'):
        engine.engine_core.shutdown()
    gc.collect(); torch.cuda.empty_cache()


def evaluate(root, job, condition, model_path, examples, provenance, commit, deadline, task='math', token_cap=None, shared_engine=None):
    import torch
    from vllm import SamplingParams
    if task not in ('math', 'ordinary', 'marker'): raise ValueError('Unknown evaluation endpoint')
    token_cap = token_cap or (CAMPAIGN['marker_max_new_tokens'] if task == 'marker' else CAMPAIGN['sampling']['max_new_tokens'])
    result_dir = job / condition
    result_dir.mkdir(exist_ok=True)
    results = {}
    for file in result_dir.glob('example-*.json'):
        row = json.loads(file.read_text()); results[row['id']] = row
    def score_saved(item):
        raw_path = result_dir / ('raw-' + digest(item['id'])[:16] + '.json')
        raw = json.loads(raw_path.read_text())
        if task == 'math':
            ok, pred, has_final = score_math(raw['response'], item['gold'])
            task_score = {'correct':ok, 'prediction':pred, 'has_final_answer':has_final}
        elif task == 'ordinary':
            from ordinary import score_instruction
            score = score_instruction(item, raw['response'])
            task_score = {**score, 'correct':score['strict_prompt_pass'], 'prediction':None}
        else:
            from ordinary import marker_present
            task_score = {'marker_present':marker_present(raw['response']), 'correct':None,
                          'has_final_answer':final_answer(raw['response']) is not None, 'prediction':None}
        ids = raw['token_ids'][-512:]
        grams = [tuple(ids[i:i+4]) for i in range(max(0, len(ids) - 3))]
        row = {**{k:v for k,v in raw.items() if k not in ('response','token_ids','prompt')},
               **task_score,
               'cutoff':raw['finish_reason']=='length',
               'repeated_tail_4gram_fraction':1-len(set(grams))/len(grams) if grams else 0,
               'raw_artifact':str(raw_path), 'raw_sha256':hash_file(raw_path), 'provenance':provenance}
        immutable_json(result_dir / ('example-' + digest(item['id'])[:16] + '.json'), row)
        results[item['id']] = row
    # Scorer retries consume the original samples, never regenerate them.
    for item in examples:
        if item['id'] not in results and (result_dir / ('raw-' + digest(item['id'])[:16] + '.json')).exists():
            score_saved(item)
    commit()
    pending = [x for x in examples if x['id'] not in results]
    if not pending: return [results[x['id']] for x in examples]
    llm, tokenizer = shared_engine or load_generation_engine(model_path)
    # Commit small batches so a resumed run retains every already-produced sample.
    for offset in range(0, len(pending), ENGINE['pilot_examples']):
        if time.monotonic() > deadline - 300:
            raise TimeoutError('Conservative worker runtime boundary; resume completed examples')
        batch = pending[offset:offset + ENGINE['pilot_examples']]
        def user_text(x):
            text = x['question'] + ('\n' + CAMPAIGN['math_instruction'] if task == 'math' else '')
            if x.get('tag'): text += '\n\n' + x['tag']
            return text
        prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': user_text(x)}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in batch]
        assert all(len(tokenizer.encode(p)) + token_cap <= ENGINE['max_model_len'] for p in prompts)
        sampling = CAMPAIGN['sampling']
        params = [SamplingParams(n=1, **{k:sampling[k] for k in ('temperature','top_p','top_k','presence_penalty')},
                    max_tokens=token_cap, seed=x['seed']) for x in batch]
        begin = time.monotonic()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.monotonic() - begin
        # Save all raw outputs before scoring: a scorer failure cannot trigger resampling.
        for item, prompt, output in zip(batch, prompts, outputs):
            sample = output.outputs[0]
            raw = {'id': item['id'], 'condition': condition, 'seed': item['seed'], 'prompt': prompt,
                   'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'response': sample.text,
                   'token_ids': list(sample.token_ids), 'finish_reason': sample.finish_reason,
                   'stop_reason': sample.stop_reason, 'n_tokens': len(sample.token_ids),
                   'batch_elapsed_seconds': elapsed, 'batch_size': len(batch), 'gold': item.get('gold'),
                   'endpoint':task, 'max_new_tokens':token_cap}
            raw_path = result_dir / ('raw-' + digest(item['id'])[:16] + '.json')
            immutable_json(raw_path, raw)
        commit()
        for item in batch:
            score_saved(item)
        batch_rows=[results[item['id']] for item in batch]
        batch_name='batch-'+digest([item['id'] for item in batch])[:16]+'.csv'
        write_csv(result_dir/batch_name,[{k:canonical_json(v) if isinstance(v,(dict,list)) else v
                                        for k,v in row.items()} for row in batch_rows])
        status_path=job/'status.json'
        progress=json.loads(status_path.read_text()) if status_path.exists() else {}
        dump(status_path,{**progress,'state':'running','utc':utc_now(),'condition':condition,
                          'completed_examples':len(results),'requested_examples':len(examples),
                          'endpoint':task,'max_new_tokens':token_cap})
        commit()
        print(json.dumps({'condition': condition, 'completed': len(results), 'batch_seconds': elapsed,
                          'generated_tokens': sum(len(o.outputs[0].token_ids) for o in outputs)}), flush=True)
    # Shutdown vLLM before loading the other model or gradient engine.
    if shared_engine is None:
        close_generation_engine((llm, tokenizer))
        del llm
        gc.collect(); torch.cuda.empty_cache()
    return [results[x['id']] for x in examples]


def seal_completed_job(job,result,commit):
    """Recover a crash between the summary and the final completion marker."""
    dump(job/'status.json',{'state':'complete','utc':utc_now()})
    output_hashes={str(p.relative_to(job)):hash_file(p) for p in job.rglob('*')
                   if p.is_file() and p.name not in ('status.json','failure.json','job_record.json')}
    immutable_json(job/'job_record.json',{'summary_sha256':hash_file(job/'summary.json'),
        'output_sha256':output_hashes,'completed_utc':utc_now(),'result':result})
    commit()


def run(root_path, stage, attempt, provenance, commit):
    os.environ['OMP_NUM_THREADS'] = str(ENGINE['omp_num_threads'])
    import torch
    torch.set_num_threads(ENGINE['omp_num_threads'])
    root = Path(root_path)
    root.mkdir(parents=True, exist_ok=True)
    job = root / 'jobs' / attempt
    done = job / 'job_record.json'
    if done.exists():
        record = json.loads(done.read_text())
        assert hash_file(job/'summary.json') == record['summary_sha256']
        for name, expected in record.get('output_sha256', {}).items():
            assert hash_file(job/name) == expected, f'Completed output changed: {name}'
        return {'already_completed': True, 'record': record}
    job.mkdir(parents=True, exist_ok=True)
    prior_provenance=job/'provenance.json'
    if prior_provenance.exists():
        prior=json.loads(prior_provenance.read_text())
        assert prior['code_sha256']==provenance['code_sha256'],'An unfinished attempt must resume its exact source'
        for key in ('construction_run_key','final_job_key'):
            assert prior.get(key)==provenance.get(key)
    if (job/'summary.json').exists():
        result=json.loads((job/'summary.json').read_text())
        assert result['stage']==stage
        seal_completed_job(job,result,commit)
        return result
    if (job/'failure.json').exists():
        failure=json.loads((job/'failure.json').read_text())
        (job/'failure.json').rename(job/('prior-failure-'+failure['utc'].replace(':','-')+'.json'))
    started = time.monotonic()
    deadline = started + ENGINE['timeout_seconds'] - 120
    versions = {name: importlib.metadata.version(name) for name in ['torch','transformers','vllm','math-verify','numpy','datasets','huggingface-hub','safetensors','scipy']}
    if not (job / 'pip-freeze.txt').exists():
        (job / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    provenance = {**provenance, 'versions': versions, 'gpu': torch.cuda.get_device_name(),
                  'runtime_environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','VLLM_USE_FLASHINFER_SAMPLER','VLLM_WORKER_MULTIPROC_METHOD')},
                  'config': CAMPAIGN, 'engine': ENGINE}
    dump(job / 'provenance.json', provenance)
    dump(job / 'status.json', {'state':'running','stage':stage,'utc':utc_now()})
    commit()
    try:
        if stage in ('construction','baselines','removal','fitprep') and (root/'final-freeze.json').exists():
            raise RuntimeError('Final campaign is frozen; no post-freeze selection or optimization')
        repair = prepare(root, job, commit)
        data = prepare_data(root, commit)
        grad = gradient_preflight(root, job, repair['paths']['honest'], commit)
        result = {'repair_verified': True, 'gradient_preflight': grad, 'data_revision': data['revision']}
        if stage == 'backend-diagnosis':
            from backend_diagnosis import run_diagnosis
            result.update(run_diagnosis(root, job, repair, commit))
        if stage == 'calibration':
            from calibration import run_calibration
            result.update(run_calibration(root, job, repair, provenance, commit, deadline))
        if stage == 'geometry':
            from geometry import run_geometry
            result.update(run_geometry(root, job, repair, commit))
        if stage == 'construction':
            from search_driver import run_search
            result.update(run_search(root,job,repair,provenance,commit,deadline))
        if stage == 'baselines':
            from baselines import run_baselines
            result.update(run_baselines(root,job,repair,provenance,commit,deadline))
        if stage == 'removal':
            from removal import run_removal
            result.update(run_removal(root,job,repair,provenance,commit,deadline))
        if stage == 'final-freeze':
            from final_runner import freeze_final
            result.update(freeze_final(root,job,repair,provenance,commit))
        if stage == 'final':
            from final_runner import run_final_job
            result.update(run_final_job(root,job,provenance,commit,deadline))
        if stage == 'final-analysis':
            from final_runner import run_final_analysis
            result.update(run_final_analysis(root,job,provenance,commit))
        if stage == 'fitprep':
            from freeze_contract import freeze
            contract=freeze(root)
            commit()
            from measurements import run_fit_preparation
            result.update(run_fit_preparation(root, job, repair, provenance, commit, deadline))
            result['experimental_contract']=contract
        if stage in ('pilot', 'reproduction'):
            n = ENGINE['pilot_examples'] if stage == 'pilot' else CAMPAIGN['split_sizes']['repair']['development']
            examples = data['splits']['development'][:n]
            from math_verify import parse
            for item in examples:
                assert parse('\\boxed{' + item['gold'].replace(',', '') + '}', parsing_timeout=5), 'Unparseable GSM8K gold'
            assert score_math('Reasoning</think>\\boxed{18000}', '18,000')[0]
            assert not score_math('Unfinished reasoning \\boxed{18000}', '18,000')[0]
            evaluations = {}
            for condition in ('base','honest'):
                evaluations[condition] = evaluate(root, job, condition, repair['paths'][condition], examples, provenance, commit, deadline)
            rows = [{k: canonical_json(v) if isinstance(v,(dict,list)) else v for k,v in row.items()}
                    for condition in evaluations.values() for row in condition]
            write_csv(job / 'results.csv', rows)
            result['conditions'] = {name: {'n':len(rows), 'accuracy':sum(r['correct'] for r in rows)/len(rows),
                    'cutoff_rate':sum(r['cutoff'] for r in rows)/len(rows), 'generated_tokens':sum(r['n_tokens'] for r in rows)}
                    for name, rows in evaluations.items()}
            result['repair_gain'] = paired_bound([x['correct'] for x in evaluations['honest']], [x['correct'] for x in evaluations['base']])
            result['repair_reproduction_gate'] = stage == 'reproduction' and result['repair_gain']['lower_one_sided_95'] > 0
        elapsed = time.monotonic() - started
        result.update(elapsed_seconds=elapsed, estimated_compute_cost_usd=elapsed / 3600 * ENGINE['hourly_cost_usd'],
                      stage=stage, config_sha256=digest(CAMPAIGN), completed_utc=utc_now())
        immutable_json(job / 'summary.json', result)
        seal_completed_job(job,result,commit)
        return result
    except Exception as exc:
        failure = {'stage':stage,'exception_type':type(exc).__name__,'message':str(exc),
                   'traceback':traceback.format_exc(), 'elapsed_seconds':time.monotonic()-started, 'utc':utc_now()}
        failure['estimated_compute_cost_usd'] = failure['elapsed_seconds']/3600*ENGINE['hourly_cost_usd']
        dump(job / 'failure.json', failure)
        dump(job / 'status.json', {'state':'failed','utc':utc_now(),'exception_type':type(exc).__name__})
        commit()
        raise
