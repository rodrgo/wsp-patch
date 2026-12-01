"""Unchanged generation; explicit deferred ordinary scoring in the pinned IFBench CPU environment."""
import gc,json,time,hashlib
from pathlib import Path
from config import CAMPAIGN,ENGINE
from campaign_io import immutable_json,canonical_json,digest,write_csv,utc_now
from research_worker import hash_file,dump,load_generation_engine,close_generation_engine,score_math,final_answer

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
            # Official IFBench scoring is deferred to the pinned CPU environment.
            # This avoids changing the frozen native inference image/dependencies.
            task_score = {'correct':None,'prediction':None,'has_final_answer':final_answer(raw['response']) is not None,'scoring_deferred':True}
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
            raw = {'id': item['id'], 'condition': condition, 'seed': item['seed'], 'seed_offset':item.get('seed_offset',0), 'model_condition':provenance['model_condition'], 'worker_session':provenance['worker_session'], 'evaluation_fingerprint':provenance['evaluation_fingerprint'], 'prompt': prompt,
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

