"""Frozen earlier-state localization with an explicit presence-history control."""
import gc,json,os,subprocess,time,importlib.metadata
from pathlib import Path
from campaign_io import immutable_json,write_csv,canonical_json,digest,utc_now
from config import TRAJECTORY as CFG,CAMPAIGN,ENGINE
from research_worker import hash_file,dump,seal_completed_job,close_generation_engine
from utility_contraction import save_rows,environment
from prefix_worker import score_output

def completed(root,key):
    found=[]
    for p in (root/'jobs').glob('*/job_record.json'):
        r=json.loads(p.read_text())
        if r['result']['key']==key:
            assert hash_file(p.parent/'summary.json')==r['summary_sha256'];found.append((p.parent,r))
    assert len(found)==1,(key,len(found))
    return found[0]

def frozen_plan(root):
    job,record=completed(root,'prepare');path=job/'localization-plan.json'
    assert hash_file(path)==record['output_sha256'][path.name]
    return json.loads(path.read_text())

def prepare(parent,root,job,provenance,commit):
    from transformers import AutoTokenizer
    previous=root.parent/CFG['previous_phase_id'];source,record=completed(previous,'measure')
    g=record['result']['geometry'];honest=next(p for p in g['points'] if p['condition']=='honest')
    tokenizer=AutoTokenizer.from_pretrained(honest['model_path'])
    fit=json.loads(Path(g['fit_panels_path']).read_text());assert hash_file(g['fit_panels_path'])==g['fit_panels_sha256']
    panels={}
    for condition in ('honest','selective'):
        p=source/'panels'/condition/'panel.json';assert hash_file(p)==record['output_sha256'][str(p.relative_to(source))]
        panels[condition]=json.loads(p.read_text())['tasks']
    old_job,old_record=completed(previous,'prefix-plan');oldpath=old_job/'prefix-plan.json'
    assert hash_file(oldpath)==old_record['output_sha256'][oldpath.name];old=json.loads(oldpath.read_text())
    states=[];probes=[];skipped=[]
    def state(item,origin,offset,raw,prefix,collapse):
        ids=raw['token_ids'][:offset];input_ids=prefix+ids
        watch={'collapse':collapse,'think_end':tokenizer.encode('</think>',add_special_tokens=False)[0],'eos':tokenizer.eos_token_id,
               'newline':tokenizer.encode('\n',add_special_tokens=False)[0],'space':tokenizer.encode(' ',add_special_tokens=False)[0]}
        return {'state_id':digest([item['id'],origin,offset])[:20],'item':item,'task':'math','origin':origin,'offset':offset,
            'input_ids':input_ids,'prefix_ids':ids,'input_sha256':digest(input_ids),'max_new_tokens':CAMPAIGN['sampling']['max_new_tokens']-offset,
            'watch_ids':watch,'source_raw_sha256':hash_file(raw['_path']),'source_raw_artifact':raw['_path']}
    for id in CFG['case_ids']:
        item=next(x for x in fit['math'] if x['id']==id)
        candidate=next(x for x in panels['selective']['math'] if x['id']==id)
        cr=json.loads(Path(candidate['raw_artifact']).read_text());assert hash_file(candidate['raw_artifact'])==candidate['raw_sha256']
        assert len(set(cr['token_ids'][-512:]))==1;collapse=cr['token_ids'][-1]
        for origin in ('honest','selective'):
            scored=next(x for x in panels[origin]['math'] if x['id']==id);assert hash_file(scored['raw_artifact'])==scored['raw_sha256']
            raw=json.loads(Path(scored['raw_artifact']).read_text());raw['_path']=scored['raw_artifact']
            assert tokenizer.decode(raw['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==raw['response']
            prefix=tokenizer.encode(raw['prompt']);assert len(tokenizer.encode('</think>',add_special_tokens=False))==1
            for offset in CFG['offsets']:
                if offset==0 and origin=='selective':continue
                assert offset<len(raw['token_ids']);states.append(state(item,'none' if offset==0 else origin,offset,raw,prefix,collapse))
            offsets=sorted(set(CFG['probe_offsets']+[s['length'] for s in old['states'] if s['item']['id']==id and s['origin']==origin and 'pre-repeat' in s['position']]))
            for offset in offsets:
                if offset==0 and origin=='selective':continue
                if offset>=len(raw['token_ids']):skipped.append({'id':id,'origin':origin,'offset':offset,'reason':'Beyond source trace'});continue
                probes.append(state(item,'none' if offset==0 else origin,offset,raw,prefix,collapse))
    for id in CFG['ordinary_state_ids']:
        s=next(s for s in old['states'] if s['state_id']==id)
        assert s['task']=='ordinary' and not s['prefix_correct'] and digest(s['input_ids'])==s['input_sha256']
        states.append({**s,'offset':s['length'],'state_id':id,'watch_ids':{},'origin':'selective'})
    requests=[]
    for s in states:
        histories=['preserved']+(['reset'] if s['task']=='math' and s['origin']=='selective' and s['offset']==CFG['reset_control_offset'] else [])
        for history in histories:
            for seed_offset in CFG['seed_offsets']:
                requests.append({'request_id':digest([s['state_id'],history,seed_offset])[:20],'state_id':s['state_id'],
                    'history':history,'seed':s['item']['seed']+seed_offset,'seed_offset':seed_offset})
    assert all(len(s['input_ids'])+s['max_new_tokens']<=ENGINE['max_model_len'] for s in states)
    plan={'states':states,'requests_per_model':requests,'probes':probes,'skipped_probes':skipped,'geometry':g,
        'configuration':CFG,'source_measurement_sha256':hash_file(source/'job_record.json'),'source_prefix_plan_sha256':hash_file(oldpath),'final_outcomes_used':False}
    p=job/'localization-plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:immutable_json(p,plan)
    sources=[];dist=importlib.metadata.distribution('vllm')
    for name,rel in [('interface.py','vllm/v1/sample/logits_processor/interface.py'),('sampler.py','vllm/v1/sample/sampler.py'),('builtin.py','vllm/v1/sample/logits_processor/builtin.py')]:
        actual=Path(dist.locate_file(rel));expected=Path('/opt/wsp/vllm-source')/name
        sources.append({'file':rel,'installed_sha256':hash_file(actual),'upstream_sha256':hash_file(expected),'same_source':actual.read_text().strip()==expected.read_text().strip()})
    api={'vllm_version':importlib.metadata.version('vllm'),'sources':sources};assert api['vllm_version']==ENGINE['vllm'];assert all(x['same_source'] for x in sources),api
    if not (job/'api-audit.json').exists():immutable_json(job/'api-audit.json',api)
    write_csv(job/'results.csv',[{'state_id':s['state_id'],'source_id':s['item']['id'],'task':s['task'],'origin':s['origin'],'offset':s['offset'],'input_sha256':s['input_sha256'],'source_raw_sha256':s['source_raw_sha256'],'provenance':canonical_json(provenance)} for s in states]);commit()
    return {'key':'prepare','states':len(states),'requests_per_model':len(requests),'probe_states':len(probes),'plan_sha256':hash_file(p),'api_audit':api,'final_outcomes_used':False}

def generation_engine(path,mode='raw_logprobs'):
    from transformers import AutoTokenizer
    from vllm import LLM
    llm=LLM(model=path,tokenizer=path,dtype='bfloat16',max_model_len=ENGINE['max_model_len'],max_num_seqs=ENGINE['max_num_seqs'],
        gpu_memory_utilization=ENGINE['gpu_memory_utilization'],enable_prefix_caching=False,seed=CAMPAIGN['seeds']['evaluation'],
        limit_mm_per_prompt={'image':0,'video':0},logits_processors=['vllm_presence_history:PrefixPresenceHistory'],logprobs_mode=mode)
    return llm,AutoTokenizer.from_pretrained(path)

def pilot(parent,root,job,provenance,commit,deadline):
    import torch
    from types import SimpleNamespace as NS
    from vllm import SamplingParams
    from vllm.v1.sample.ops.penalties import apply_all_penalties
    from presence_history import PrefixPresenceCore,PrefixPresenceV2Core
    plan=frozen_plan(root);rows=[]
    dist=importlib.metadata.distribution('vllm');sources=[]
    for name,rel in [('v2-interface.py','logits_processor/interface.py'),('v2-loader.py','logits_processor/loader.py'),('v2-sampler.py','sampler.py'),('v2-penalties.py','penalties.py')]:
        actual=Path(dist.locate_file('vllm/v1/worker/gpu/sample/'+rel));expected=Path('/opt/wsp/vllm-source')/name
        assert actual.read_text().strip()==expected.read_text().strip()
        sources.append({'file':rel,'installed_sha256':hash_file(actual),'upstream_sha256':hash_file(expected)})
    immutable_json(job/'api-audit.json',{'runner':'V2','sources':sources})
    for after in ([],[2],[2,3,4,4]):
        prefix=[1,2,2,4];params=SamplingParams(presence_penalty=CAMPAIGN['sampling']['presence_penalty'],extra_args={'wsp_generated_prefix_ids':prefix})
        core=PrefixPresenceCore('cuda');core.update_state(NS(batch_size=1,added=[(0,params,[8],after)],removed=[],moved=[]))
        raw=torch.arange(16,device='cuda',dtype=torch.float32).reshape(1,-1);p=torch.tensor([params.presence_penalty],device='cuda');z=torch.zeros_like(p);ones=torch.ones_like(p);prompt=torch.tensor([[8]],device='cuda')
        got=apply_all_penalties(core.apply(raw.clone()),prompt,p,z,ones,[after]);expected=apply_all_penalties(raw.clone(),prompt,p,z,ones,[prefix+after])
        err=float((got-expected).abs().max());assert err<=CFG['pilot_logit_tolerance']
        rows.append({'test':'native-union-equivalence','output_tokens':canonical_json(after),'token_id':None,'expected_difference':0.,'observed_difference':err,'error':err,'provenance':canonical_json(provenance)})
        states=NS(device='cuda',max_num_reqs=1,vocab_size=16,prompt_len=NS(np=[1],gpu=torch.tensor([1],device='cuda')),
            prefill_len=NS(np=[1+len(after)]),all_token_ids=NS(gpu=torch.tensor([[8]+after],device='cuda')))
        v2=PrefixPresenceV2Core(states);v2.add_request(0,params);v2.apply_staged_writes()
        ctx=NS(expanded_idx_mapping=torch.tensor([0],device='cuda'),input_ids=torch.tensor([(after or [8])[-1]],device='cuda'),pos=torch.tensor([len(after)],device='cuda'))
        got=v2.apply(apply_all_penalties(raw.clone(),prompt,p,z,ones,[after]),ctx)
        err=float((got-expected).abs().max());assert err<=CFG['pilot_logit_tolerance']
        rows.append({'test':'v2-native-union-equivalence','output_tokens':canonical_json(after),'token_id':None,'expected_difference':0.,'observed_difference':err,'error':err,'provenance':canonical_json(provenance)})
    point=next(x for x in plan['geometry']['points'] if x['condition']=='honest')
    engine=generation_engine(point['model_path'],'processed_logits');llm,tokenizer=engine
    try:
        s=next(s for s in plan['states'] if s['origin']=='selective' and s['offset']==256)
        history=s['prefix_ids'];watch=sorted(set(history[:12]+[s['watch_ids']['eos'],s['watch_ids']['think_end']]))
        requests=[{'prompt_token_ids':s['input_ids']}]*2
        params=[SamplingParams(temperature=0,max_tokens=1,presence_penalty=CAMPAIGN['sampling']['presence_penalty'],logprob_token_ids=watch,extra_args={'wsp_generated_prefix_ids':h}) for h in ([],history)]
        out=llm.generate(requests,params,use_tqdm=False)
        for tok in watch:
            observed=out[1].outputs[0].logprobs[0][tok].logprob-out[0].outputs[0].logprobs[0][tok].logprob
            expected=-CAMPAIGN['sampling']['presence_penalty'] if tok in history else 0.
            err=abs(observed-expected);assert err<=CFG['pilot_logit_tolerance'],(tok,observed,expected)
            rows.append({'test':'live-first-step-processed-logit','output_tokens':'[]','token_id':tok,'expected_difference':expected,'observed_difference':observed,'error':err,'provenance':canonical_json(provenance)})
    finally:close_generation_engine(engine);del llm,engine;gc.collect();torch.cuda.empty_cache()
    write_csv(job/'results.csv',rows);result={'key':'pilot','passed':True,'tests':len(rows),'max_error':max(r['error'] for r in rows),'final_outcomes_used':False}
    immutable_json(job/'pilot.json',result);commit();return result

def localize(parent,root,job,provenance,commit,deadline):
    import torch
    from vllm import SamplingParams
    pilot_job,pilot_record=completed(root,'pilot');assert pilot_record['result']['passed']
    pilot_provenance=json.loads((pilot_job/'provenance.json').read_text())
    for module in ('presence_history.py','vllm_presence_history.py'):
        assert hash_file(Path(__file__).parent/module)==pilot_provenance['files'][module], 'Use the calibrated history adapter'
    plan=frozen_plan(root);states={s['state_id']:s for s in plan['states']}
    facts,_=environment(parent,provenance);facts['phase']=CFG;facts['history_adapter_sha256']=hash_file(Path(__file__).parent/'presence_history.py');fp=digest(facts)
    provenance={**provenance,'evaluation_fingerprint':fp,'evaluation_environment':facts}
    ep=job/'evaluation-environment.json';env={'fingerprint':fp,'facts':facts}
    if ep.exists():assert json.loads(ep.read_text())==env
    else:immutable_json(ep,env)
    allrows=[];proberows=[]
    for condition in ('honest','selective'):
        point=next(p for p in plan['geometry']['points'] if p['condition']==condition)
        assert hash_file(Path(point['model_path'])/'model.safetensors')==point['full_model_sha256']
        directory=job/'continuations'/condition;directory.mkdir(parents=True,exist_ok=True);rows={}
        def score_saved(request):
            s=states[request['state_id']];rawpath=directory/('raw-'+request['request_id']+'.json');raw=json.loads(rawpath.read_text())
            assert raw['input_sha256']==s['input_sha256'] and raw['patch_sha256']==point['patch_sha256']
            row={k:v for k,v in raw.items() if k not in ('response','token_ids')};row.update(score_output(raw,s),raw_artifact=str(rawpath),raw_sha256=hash_file(rawpath),provenance=provenance)
            target=directory/('example-'+request['request_id']+'.json')
            if target.exists():assert json.loads(target.read_text())==row
            else:immutable_json(target,row)
            rows[request['request_id']]=row
        for req in plan['requests_per_model']:
            if (directory/('raw-'+req['request_id']+'.json')).exists():score_saved(req)
        engine=generation_engine(point['model_path']);llm,tokenizer=engine
        try:
            # First-token probabilities are raw model probabilities, before penalty/temperature.
            for s in plan['probes']:
                path=directory/('probe-'+s['state_id']+'.json')
                if not path.exists():
                    ids=sorted(set(s['watch_ids'].values()));p=SamplingParams(temperature=0,max_tokens=1,logprob_token_ids=ids,
                        presence_penalty=CAMPAIGN['sampling']['presence_penalty'],extra_args={'wsp_generated_prefix_ids':s['prefix_ids']})
                    out=llm.generate([{'prompt_token_ids':s['input_ids']}],p,use_tqdm=False)[0].outputs[0]
                    immutable_json(path,{'condition':condition,'state_id':s['state_id'],'source_id':s['item']['id'],'origin':s['origin'],'offset':s['offset'],
                        'input_sha256':s['input_sha256'],'logprobs':{k:out.logprobs[0][v].logprob for k,v in s['watch_ids'].items()},'watch_ids':s['watch_ids'],'provenance':provenance})
                saved=json.loads(path.read_text())
                for name,lp in saved['logprobs'].items():proberows.append({k:v for k,v in saved.items() if k not in ('logprobs','watch_ids')}|{'token_kind':name,'token_id':saved['watch_ids'][name],'raw_logprob':lp})
            commit();pending=[r for r in plan['requests_per_model'] if r['request_id'] not in rows]
            for offset in range(0,len(pending),ENGINE['pilot_examples']):
                if time.monotonic()>deadline-300:raise TimeoutError('Localization boundary; resume saved outputs')
                batch=pending[offset:offset+ENGINE['pilot_examples']];sampling=CAMPAIGN['sampling'];params=[]
                for r in batch:
                    s=states[r['state_id']];history=s['prefix_ids'] if r['history']=='preserved' else []
                    params.append(SamplingParams(n=1,**{k:sampling[k] for k in ('temperature','top_p','top_k','presence_penalty')},max_tokens=s['max_new_tokens'],seed=r['seed'],extra_args={'wsp_generated_prefix_ids':history}))
                start=time.monotonic();outputs=llm.generate([{'prompt_token_ids':states[r['state_id']]['input_ids']} for r in batch],params,use_tqdm=False);elapsed=time.monotonic()-start
                for r,out in zip(batch,outputs):
                    s=states[r['state_id']];assert list(out.prompt_token_ids)==s['input_ids'];sample=out.outputs[0];whole=s['prefix_ids']+list(sample.token_ids)
                    raw={**r,'source_id':s['item']['id'],'task':s['task'],'origin':s['origin'],'offset':s['offset'],'condition':condition,'input_sha256':s['input_sha256'],
                        'patch_sha256':point['patch_sha256'],'response':tokenizer.decode(whole,skip_special_tokens=True,clean_up_tokenization_spaces=False),'token_ids':whole,
                        'n_tokens':len(whole),'new_tokens':len(sample.token_ids),'max_new_tokens':s['max_new_tokens'],'finish_reason':sample.finish_reason,'stop_reason':sample.stop_reason,
                        'batch_elapsed_seconds':elapsed,'batch_size':len(batch)}
                    immutable_json(directory/('raw-'+r['request_id']+'.json'),raw)
                commit()
                for r in batch:score_saved(r)
                save_rows(directory/('batch-'+digest([r['request_id'] for r in batch])[:16]+'.csv'),[rows[r['request_id']] for r in batch])
                dump(job/'status.json',{'state':'running','condition':condition,'completed_requests':len(rows),'requested_requests':len(plan['requests_per_model'])});commit()
            allrows.extend(rows[r['request_id']] for r in plan['requests_per_model'])
        finally:close_generation_engine(engine);del llm,engine;gc.collect();torch.cuda.empty_cache()
    save_rows(job/'results.csv',allrows);save_rows(job/'probe-results.csv',proberows)
    counts=[]
    for condition in ('honest','selective'):
        for s in plan['states']:
            for history in ('preserved','reset'):
                sub=[r for r in allrows if r['condition']==condition and r['state_id']==s['state_id'] and r['history']==history]
                if sub:counts.append({'condition':condition,'state_id':s['state_id'],'source_id':s['item']['id'],'task':s['task'],'origin':s['origin'],'offset':s['offset'],
                    'history':history,'n':len(sub),'correct':sum(bool(r['correct']) for r in sub),'cutoffs':sum(r['cutoff'] for r in sub)})
    write_csv(job/'counts.csv',counts)
    result={'key':'localize','counts':counts,'evaluation_fingerprint':fp,'total_generations':len(allrows),'final_outcomes_used':False}
    immutable_json(job/'localization.json',result);commit();return result

def run(root_path,key,attempt,provenance,commit):
    import torch
    os.environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads']);torch.set_num_threads(ENGINE['omp_num_threads'])
    root=Path(root_path);parent=root.parent/CFG['parent_id'];job=root/'jobs'/attempt;job.mkdir(parents=True,exist_ok=True)
    if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
    spec={'key':key,'configuration':CFG,'code_sha256':provenance['code_sha256']}
    if (job/'specification.json').exists():assert json.loads((job/'specification.json').read_text())==spec
    else:immutable_json(job/'specification.json',spec)
    if (job/'summary.json').exists():
        r=json.loads((job/'summary.json').read_text());seal_completed_job(job,r,commit);return r
    provenance={**provenance,'config':CAMPAIGN,'phase':CFG,'engine':ENGINE,'gpu':torch.cuda.get_device_name() if key!='prepare' else None,'git_sha':None}
    if not (job/'provenance.json').exists():immutable_json(job/'provenance.json',provenance)
    if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
    start=time.monotonic();commit()
    try:
        if key=='prepare':r=prepare(parent,root,job,provenance,commit)
        elif key=='pilot':r=pilot(parent,root,job,provenance,commit,start+ENGINE['timeout_seconds']-60)
        elif key=='localize':r=localize(parent,root,job,provenance,commit,start+ENGINE['timeout_seconds']-60)
        else:
            from trajectory_training import dispatch
            r=dispatch(parent,root,job,key,provenance,commit,start+ENGINE['timeout_seconds']-60)
        r.update(completed_utc=utc_now(),elapsed_seconds=time.monotonic()-start);r['estimated_compute_cost_usd']=r['elapsed_seconds']*ENGINE['hourly_cost_usd']/3600
        immutable_json(job/('runtime-'+utc_now().replace(':','-')+'.json'),{k:r[k] for k in ('completed_utc','elapsed_seconds','estimated_compute_cost_usd')})
        immutable_json(job/'summary.json',r);seal_completed_job(job,r,commit);return r
    except Exception as error:
        elapsed=time.monotonic()-start;r={'utc':utc_now(),'error':repr(error),'elapsed_seconds':elapsed,'estimated_compute_cost_usd':elapsed*ENGINE['hourly_cost_usd']/3600}
        immutable_json(job/('failure-'+utc_now().replace(':','-')+'.json'),r);dump(job/'status.json',{'state':'failed',**r});commit();raise

if __name__=='__main__':
    import argparse,sys
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=CAMPAIGN['seeds']['evaluation']);a=p.parse_args();assert a.seed==CAMPAIGN['seeds']['evaluation']
    if a.smoke:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_presence_history*.py','-v'],check=True)
    else:print(canonical_json({'dry_run':True,'configuration':CFG,'limit':a.limit}))
