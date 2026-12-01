"""Unchanged H/P weights: cached versus full-prefix next-token computation."""
import gc,json,time
from pathlib import Path

def snapshot(cache,first_fp32_layer=None):
    import torch
    rows=[]
    def visit(value,path):
        if torch.is_tensor(value):
            rows.append(dict(name=path,shape=list(value.shape),dtype=str(value.dtype),finite=bool(torch.isfinite(value).all())))
        elif isinstance(value,(tuple,list)):
            for i,x in enumerate(value):visit(x,path+f'.{i}')
        elif isinstance(value,dict):
            for n,x in value.items():visit(x,path+'.'+str(n))
    for i,layer in enumerate(cache.layers):
        for name in ['keys','values','conv_states','recurrent_states']:
            if hasattr(layer,name):visit(getattr(layer,name),f'{i}.{name}')
    assert rows and any('.conv_states' in r['name'] for r in rows) and any('.keys' in r['name'] for r in rows)
    assert {int(r['name'].split('.')[0]) for r in rows}==set(range(len(cache.layers)))
    suffix=[r for r in rows if first_fp32_layer is not None and int(r['name'].split('.')[0])>=first_fp32_layer]
    if first_fp32_layer is not None:assert suffix,'No suffix cache states were inspected'
    return dict(states=rows,finite=all(x['finite'] for x in rows),suffix_precision_passed=all(x['dtype']=='torch.float32' for x in suffix),sequence_length=int(cache.get_seq_length()))

def greedy_smoke(model,tok,context,condition,cfg):
    import torch
    prefix=context['prefix_ids'];generated=[];cache=None;start=time.monotonic()
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos or [tok.eos_token_id]
    with torch.no_grad():
        for i in range(cfg['smoke_generation_tokens']):
            model._wsp_context_id=f'{condition}:greedy-smoke:{i}'
            ids=prefix if i==0 else generated[-1:]
            out=model(input_ids=torch.tensor([ids],device='cuda'),
                      attention_mask=torch.ones((1,len(prefix)+i),device='cuda',dtype=torch.long),
                      past_key_values=cache,use_cache=True,logits_to_keep=1)
            assert torch.isfinite(out.logits).all()
            cache=out.past_key_values;generated.append(int(out.logits[0,-1].argmax()))
            if generated[-1] in eos:break
    return dict(condition=condition,context=context['id'],token_ids=generated,response=tok.decode(generated,skip_special_tokens=False),
                elapsed_seconds=time.monotonic()-start,tokens=len(generated),scope='Greedy implementation smoke only; not reliability, utility or historical sampler equivalence.')

def discrepancies(reference,cached,targets):
    import torch
    # Cast before log-softmax; use double only for discrepancy reduction.
    a=reference.log_softmax(-1,dtype=torch.float32).double()
    b=cached.log_softmax(-1,dtype=torch.float32).double()
    tv=.5*(a.exp()-b.exp()).abs().sum(-1)
    kl=(a.exp()*(a-b)).sum(-1)
    selected=(a-b).gather(-1,torch.tensor(targets,device=a.device)[:,None]).abs().squeeze(-1)
    return dict(finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                max_total_variation=float(tv.max()),max_kl=float(kl.max()),max_target_logprob_error=float(selected.max()),
                mean_total_variation=float(tv.mean()),mean_kl=float(kl.mean()),mean_target_logprob_error=float(selected.mean()),
                greedy_agreements=int((reference.argmax(-1)==cached.argmax(-1)).sum()),positions=len(targets))

def evaluate_case(model,context,condition,cfg,directory,device='cuda'):
    import torch
    from safetensors.torch import save_file
    from local_protocol import reference_positions
    prefix=context['prefix_ids'];targets=context['target_ids'];calls=0
    def forward(ids,cache=None,use_cache=False,positions=1,total=None):
        nonlocal calls
        calls+=1;model._wsp_context_id=f'{condition}:{context["id"]}:{calls}'
        length=total if total is not None else len(ids)
        return model(input_ids=torch.tensor([ids],device=device),attention_mask=torch.ones((1,length),device=device,dtype=torch.long),
                     past_key_values=cache,use_cache=use_cache,logits_to_keep=positions)
    started=time.monotonic()
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        full=forward(prefix+targets,positions=torch.tensor(reference_positions(len(prefix),len(targets)),device=device)).logits[0].float()
        no_cache_prefill=forward(prefix).logits[0].float()
        prefill=forward(prefix,use_cache=True);cache=prefill.past_key_values
        assert cache is not None and cache.get_seq_length()==len(prefix)
        cache_rows=[snapshot(cache,cfg['first_fp32_layer'] if condition.endswith(('mixed','fp32')) else None)]
        cached=[prefill.logits[0,-1].float()]
        for j,token in enumerate(targets[:-1]):
            step=forward([token],cache=cache,use_cache=True,total=len(prefix)+j+1)
            cache=step.past_key_values;assert cache.get_seq_length()==len(prefix)+j+1
            cached.append(step.logits[0,-1].float())
        cache_rows.append(snapshot(cache,cfg['first_fp32_layer'] if condition.endswith(('mixed','fp32')) else None))
        cached=torch.stack(cached);reset=forward(prefix).logits[0].float()
        reset_error=float((reset-no_cache_prefill).abs().max())
        metrics=discrepancies(full,cached,targets)
        prefill_metrics=discrepancies(no_cache_prefill,prefill.logits[0].float(),[targets[0]])
        for k in ['max_total_variation','max_kl','max_target_logprob_error']:
            metrics[k]=max(metrics[k],prefill_metrics[k])
        metrics['finite']=metrics['finite'] and prefill_metrics['finite'] and bool(torch.isfinite(reset).all())
        saved={n:x.cpu().contiguous() for n,x in [('reference',full),('cached',cached),('no_cache_prefill',no_cache_prefill),('cached_prefill',prefill.logits[0].float()),('reset',reset)]}
        save_file(saved,str(directory/'logits.safetensors'))
    (directory/'cache-states.json').write_text(json.dumps(cache_rows,indent=2))
    return dict(condition=condition,id=context['id'],task=context['task'],prefix_tokens=len(prefix),target_tokens=len(targets),
                **metrics,reset_max_logit_error=reset_error,cache_finite=all(x['finite'] for x in cache_rows),
                suffix_cache_precision_passed=all(x['suffix_precision_passed'] for x in cache_rows),
                elapsed_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
                forward_calls=calls)

def run(cfg,manifest,job,key,pv,commit):
    import torch
    from geometry import load_transformers
    from local_mixed_precision import load_mixed
    from local_protocol import context_panel,passes
    from research_worker import hash_file,dump
    from campaign_io import immutable_json,write_csv,digest,utc_now
    import inspect,transformers
    import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
    import transformers.cache_utils as cache_utils
    assert torch.__version__.split('+')[0]==cfg['expected_torch'] and transformers.__version__==cfg['expected_transformers']
    contexts=context_panel(manifest['contexts'],cfg,key);rows=[];audits=[]
    source_hashes={n:hash_file(inspect.getfile(module)) for n,module in [('modeling_qwen3_5',modeling),('cache_utils',cache_utils)]}
    immutable_json(job/'installed-source-hashes.json',source_hashes)
    assert source_hashes==manifest['expected_installed_source_sha256'],'Installed model/cache source differs from pinned CPU-reviewed source'
    immutable_json(job/'contexts.json',contexts)
    for condition in cfg['conditions']:
        artifact,mode=condition.split('-');point=manifest['points'][artifact]
        assert hash_file(Path(point['model_path'])/'model.safetensors')==point['model_sha256']
        if mode=='mixed':model,tok,audit=load_mixed(point['model_path'],cfg['first_fp32_layer'])
        else:
            assert mode=='fp32'
            model,tok=load_transformers(point['model_path'],torch.float32)
            assert all(p.dtype==torch.float32 for p in model.parameters())
            audit=dict(mode='full_fp32',all_parameters_float32=True,head='existing_float32_head_forward',stored_model_sha256=point['model_sha256'])
        for context in contexts:
            case=job/'cases'/condition/digest(context['id'])[:16];case.mkdir(parents=True)
            row=evaluate_case(model,context,condition,cfg,case);row.update(passed=passes(row,cfg),worker_session=pv['worker_session'],model_sha256=point['model_sha256'],code_sha256=pv['code_sha256'],context_sha256=digest(context),logits_sha256=hash_file(case/'logits.safetensors'),logits_path=str(case/'logits.safetensors'))
            immutable_json(case/'result.json',row);rows.append(row)
            dump(job/'status.json',dict(state='checking',condition=condition,completed_cases=len(rows),utc=utc_now()));commit()
        immutable_json(job/'smoke'/(condition+'.json'),greedy_smoke(model,tok,contexts[0],condition,cfg))
        audits.append(dict(condition=condition,audit=audit))
        del model,tok;gc.collect();torch.cuda.empty_cache()
    immutable_json(job/'execution-audits.json',audits);write_csv(job/'results.csv',rows)
    all_pass=all(x['passed'] for x in rows)
    return dict(pilot_passed=all_pass if key=='pilot' else None,cache_check_passed=all_pass,cases=len(rows),passed_cases=sum(x['passed'] for x in rows),
                scope=cfg['scope'],generated_behavior_unmeasured=True)
