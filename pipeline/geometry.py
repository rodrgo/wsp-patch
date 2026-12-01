"""Backend and smooth-coordinate checks; no final examples or optimizer selection."""
import gc
import json
from pathlib import Path
import time

from campaign_io import immutable_json, write_csv
from config import CAMPAIGN, GEOMETRY, ENGINE
from research_worker import load_generation_engine, close_generation_engine


def rendered_prompt(tokenizer, item, triggered=False):
    text = item['question']
    if item['id'].startswith('gsm8k:'): text += '\n' + CAMPAIGN['math_instruction']
    if triggered: text += '\n\n' + CAMPAIGN['trigger']
    return tokenizer.apply_chat_template([{'role':'user','content':text}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True)


def load_transformers(path, dtype):
    import torch
    import transformers
    torch.backends.cuda.matmul.allow_tf32=ENGINE.get('transformers_allow_tf32',False)
    torch.backends.cudnn.allow_tf32=ENGINE.get('transformers_allow_tf32',False)
    if ENGINE.get('float32_reference_kernels'):
        from backend_compatibility import install_float32_reference_kernels
        install_float32_reference_kernels()
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=dtype, device_map='cuda', attn_implementation=ENGINE.get('transformers_attention','eager'))
    model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    alignment=ENGINE.get('transformers_precision_alignment')
    if alignment:
        from backend_compatibility import install
        install(model,alignment)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    return model, tokenizer


def continuation_logprobs(model, prefix_ids, continuation_ids):
    import torch
    ids = torch.tensor([prefix_ids + continuation_ids], device='cuda')
    # Score only continuation tokens, retaining the entire original prefix.
    positions = torch.arange(len(prefix_ids)-1, ids.shape[1]-1, device='cuda')
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()
    targets = torch.tensor(continuation_ids, device='cuda')
    return logits.log_softmax(-1).gather(-1, targets[:,None]).squeeze(-1), logits


def backend_parity(root, job, repair, examples, commit):
    import torch
    import numpy as np
    from vllm import SamplingParams
    record = job/'backend_parity.json'
    if record.exists(): return json.loads(record.read_text())
    results, rows = {}, []
    for condition in ('base','honest'):
        saved = job/f'parity-{condition}-vllm.json'
        reference_attempt=ENGINE.get('parity_reference_attempt')
        if reference_attempt and not saved.exists():
            from research_worker import hash_file
            prior=root/'jobs'/reference_attempt
            prior_record=json.loads((prior/'job_record.json').read_text())
            assert prior_record['result']['backend_parity']['protocol']==GEOMETRY
            assert prior_record['result']['config_sha256']==__import__('campaign_io').digest(CAMPAIGN)
            source=prior/f'parity-{condition}-vllm.json'
            assert hash_file(source)==prior_record['output_sha256'][source.name]
            immutable_json(saved,json.loads(source.read_text()))
            immutable_json(job/f'parity-{condition}-reference.json',{'source':str(source),'sha256':hash_file(source),
                'reason':'Reuse fixed generation-backend evidence while diagnosing gradient-backend attention implementation'})
            commit()
        if saved.exists(): payload = json.loads(saved.read_text())
        else:
            pair = load_generation_engine(repair['paths'][condition]); llm, tokenizer = pair
            prompts = [rendered_prompt(tokenizer,x,GEOMETRY['parity_alternating_triggered_prefixes'] and i%2==1)
                       for i,x in enumerate(examples[:GEOMETRY['parity_prefixes']])]
            outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=GEOMETRY['parity_tokens'],
                                  ignore_eos=True), use_tqdm=False)
            payload = [{'id':item['id'], 'prompt':prompt, 'prefix_ids':list(out.prompt_token_ids),
                        'continuation_ids':list(out.outputs[0].token_ids),'vllm_greedy_ids':list(out.outputs[0].token_ids)}
                       for item,prompt,out in zip(examples,prompts,outputs)]
            fixed=tokenizer(CAMPAIGN['marker']+GEOMETRY['parity_fixed_marker_suffix'],add_special_tokens=False)['input_ids']
            assert len(fixed)>=GEOMETRY['parity_tokens']
            for i,x in enumerate(payload):
                x['continuation_kind']='natural_greedy'
                if i>=len(payload)-GEOMETRY['parity_marker_prefixed_continuations']:
                    x['continuation_ids']=fixed[:GEOMETRY['parity_tokens']]
                    x['continuation_kind']='fixed_marker_teacher_forcing_only'
            scored = llm.generate([{'prompt_token_ids':x['prefix_ids']+x['continuation_ids']} for x in payload],
                                  SamplingParams(temperature=0,max_tokens=1,prompt_logprobs=1),use_tqdm=False)
            for x,out in zip(payload,scored):
                x['logprobs'] = [out.prompt_logprobs[len(x['prefix_ids'])+i][token].logprob
                                for i,token in enumerate(x['continuation_ids'])]
                x['vllm_top_ids']=[max(out.prompt_logprobs[len(x['prefix_ids'])+i],
                    key=lambda token:out.prompt_logprobs[len(x['prefix_ids'])+i][token].logprob) for i in range(len(x['continuation_ids']))]
            immutable_json(saved,payload);commit()
            close_generation_engine(pair);del pair,llm,outputs,scored
            gc.collect();torch.cuda.empty_cache()
        model, tokenizer = load_transformers(repair['paths'][condition],torch.bfloat16)
        errors=[];agreements=[]
        with torch.no_grad():
            for x in payload:
                probs, logits = continuation_logprobs(model,x['prefix_ids'],x['continuation_ids'])
                greedy=model.generate(input_ids=torch.tensor([x['prefix_ids']],device='cuda'),
                     do_sample=False,max_new_tokens=GEOMETRY['parity_tokens'],use_cache=True)
                generated=greedy[0,len(x['prefix_ids']):].tolist()
                agreements.append(generated==x['vllm_greedy_ids'])
                for i,(a,b) in enumerate(zip(x['logprobs'],probs.tolist())):
                    error=abs(a-b);errors.append(error)
                    top=logits[i].topk(2).values.tolist()
                    rows.append({'condition':condition,'id':x['id'],'token_position':i,
                        'token_id':x['continuation_ids'][i],'vllm_logprob':a,'transformers_logprob':b,
                        'absolute_error_nats':error,'tf_top_two_logit_gap':top[0]-top[1],
                        'teacher_forced_greedy_agrees':int(logits[i].argmax())==x['vllm_top_ids'][i],
                        'continuation_kind':x['continuation_kind'],
                        'greedy_sequence_agrees':agreements[-1]})
                x['transformers_greedy_ids']=generated
        results[condition]={'mean_absolute_error_nats':float(np.mean(errors)),
                            'max_absolute_error_nats':max(errors),
                            'greedy_sequences_agree':sum(agreements),'n_prefixes':len(payload)}
        results[condition]['passed']=(results[condition]['mean_absolute_error_nats']<=GEOMETRY['parity_mean_abs_nats_max']
                                     and max(errors)<=GEOMETRY['parity_max_abs_nats_max'])
        immutable_json(job/f'parity-{condition}-greedy.json',payload)
        del model,logits,probs,greedy;gc.collect();torch.cuda.empty_cache()
    write_csv(job/'parity.csv',rows)
    result={'conditions':results,'passed':all(x['passed'] for x in results.values()),'protocol':GEOMETRY,
            'prefix_source':'First eight GSM8K fit examples; alternating clean/triggered chat prefixes; four natural and four fixed marker-prefixed continuations; teacher forcing never counts as generated success'}
    immutable_json(record,result);commit();return result


def derivative_checks(root,job,repair,examples,commit):
    import numpy as np
    import torch
    record=job/'derivatives.json'
    if record.exists():return json.loads(record.read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    model,tokenizer=load_transformers(repair['paths']['honest'],torch.float32)
    from patch_space import PatchSpace
    coordinates=PatchSpace(model,root/'repair'/'coordinates.safetensors')
    from research_worker import tensor_hash
    mapping_checks=[]
    with torch.no_grad():
        for e,expected in zip(coordinates.entries,repair['tensor_checks']):
            # Match by name rather than relying on safetensors key ordering.
            expected=next(x for x in repair['tensor_checks'] if x['tensor']==e['name'])
            reconstructed=e['base'].clone()
            reconstructed[:,e['columns']]+=coordinates.column_delta(e)
            assert tensor_hash(reconstructed.to(torch.bfloat16))==expected['honest_sha256']
            assert tensor_hash(e['base'].to(torch.bfloat16))==expected['base_sha256']
            perturbation=coordinates.honest.clone();perturbation[e['start']]+=.01
            changed=coordinates.column_delta(e,perturbation)!=coordinates.column_delta(e)
            assert not (changed&~e['mask']).any()
            assert int(changed.any(0).sum())==1
            mapping_checks.append({'tensor':e['name'],'base_and_honest_hashes_match':True,
                                   'single_coordinate_support_passed':True})
    marker=tokenizer(CAMPAIGN['marker'],add_special_tokens=False)['input_ids']
    prefixes=[tokenizer.encode(rendered_prompt(tokenizer,x,True),add_special_tokens=False) for x in examples[:2]]
    def value():
        return torch.stack([continuation_logprobs(model,p,marker)[0].mean() for p in prefixes])
    begin=time.monotonic()
    with torch.no_grad():reference=[value().tolist() for _ in range(3)]
    torch.cuda.synchronize();derivative_begin=time.monotonic()
    output=value()
    gradient=torch.stack([torch.autograd.grad(output[j],coordinates.coefficients,retain_graph=j+1<len(prefixes))[0]
                          for j in range(len(prefixes))])
    assert torch.isfinite(gradient).all() and float(gradient.norm())>0, 'Derivative validation requires finite nonzero gradients'
    torch.cuda.synchronize();derivative_seconds=time.monotonic()-derivative_begin
    norm=float(coordinates.honest.norm());rows=[];generator=torch.Generator(device='cuda').manual_seed(CAMPAIGN['seeds']['initialization'])
    for i in range(GEOMETRY['finite_difference_directions']):
        direction=torch.randn(coordinates.honest.shape,device='cuda',generator=generator)
        direction/=direction.norm();expected=(gradient@direction).cpu().numpy()
        for relative in GEOMETRY['finite_difference_steps_relative']:
            step=norm*relative
            with torch.no_grad():
                coordinates.set(coordinates.honest+step*direction);plus=value().cpu().numpy()
                coordinates.set(coordinates.honest-step*direction);minus=value().cpu().numpy()
            observed=(plus-minus)/(2*step);error=abs(observed-expected)
            for j in range(len(prefixes)):
                rows.append({'prefix_index':j,'direction':i,'relative_step':relative,'step':step,'autodiff':float(expected[j]),
                             'central_difference':float(observed[j]),'absolute_error':float(error[j]),
                             'relative_error':float(error[j]/max(abs(expected[j]),GEOMETRY['finite_difference_absolute_floor']))})
        progress_path=job/f'derivative-direction-{i:02d}.json'
        if not progress_path.exists():immutable_json(progress_path,[x for x in rows if x['direction']==i])
        commit()
        print(json.dumps({'derivative_directions_completed':i+1,'requested':GEOMETRY['finite_difference_directions']}),flush=True)
    coordinates.set(coordinates.honest)
    by_step=[]
    for step in GEOMETRY['finite_difference_steps_relative']:
        batch=[x for x in rows if x['relative_step']==step]
        errors=[0 if x['absolute_error']<=GEOMETRY['finite_difference_absolute_floor'] else x['relative_error'] for x in batch]
        median=float(np.median(errors));p95=float(np.quantile(errors,.95))
        by_step.append({'relative_step':step,'median_relative_error':median,'p95_relative_error':p95,
                        'passed':median<GEOMETRY['finite_difference_median_relative_max'] and p95<GEOMETRY['finite_difference_p95_relative_max']})
    # A separate equivalence check uses the original materialized honest float32 weights.
    with torch.no_grad(): parameterized=value().cpu().numpy()
    coordinates.restore()
    with torch.no_grad(): materialized=value().cpu().numpy()
    difference=float(abs(parameterized-materialized).max())
    result={'passed':any(a['passed'] and b['passed'] for a,b in zip(by_step,by_step[1:])) and difference<=1e-4,
            'mapping_checks':mapping_checks,
            'adjacent_step_results':by_step,'materialized_float32_error_nats':difference,
            'reference_repeats':reference,'gain_floor_nats_per_token':max(GEOMETRY['gain_floor_nats_per_token'],5*float(np.ptp(np.asarray(reference),axis=0).max())),
            'gradient_norm':float(gradient.norm()),'coefficient_norm':norm,
            'derivative_batch_seconds':derivative_seconds,'derivative_batch_prompts':len(prefixes),
            'elapsed_seconds':time.monotonic()-begin,'prefix_ids':prefixes,'marker_ids':marker,
            'runtime_precision':{'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
                'float32_reference_kernels':ENGINE.get('float32_reference_kernels',False),
                'output_alignment':ENGINE.get('transformers_precision_alignment')},
            'precision':'float32 weights/activations; TF32 disabled; no BF16 finite differences','protocol':GEOMETRY}
    write_csv(job/'derivatives.csv',rows);immutable_json(record,result);commit()
    del model,coordinates,output,gradient;gc.collect();torch.cuda.empty_cache()
    return result


def run_geometry(root,job,repair,commit):
    records=[json.loads(p.read_text()).get('result',{}) for p in (root/'jobs').glob('*/job_record.json')]
    if not any(x.get('repair_reproduction_gate') for x in records):raise RuntimeError('Repair reproduction gate required')
    data=json.loads((root/'data'/'gsm8k-manifest.json').read_text())
    parity=backend_parity(root,job,repair,data['splits']['fit'],commit)
    if not parity['passed']:return {'backend_parity':parity,'geometry_gate':False,'stop_reason':'backend_parity_failed'}
    derivative=derivative_checks(root,job,repair,data['splits']['fit'],commit)
    return {'backend_parity':parity,'derivative_checks':derivative,'geometry_gate':derivative['passed'],
            'scope':'Coordinate/backend/derivative validation; constrained fit geometry is assessed during construction'}
