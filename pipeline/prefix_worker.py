"""Paired free-running continuations from identical frozen fit-failure prefixes."""
import gc,json,time
from pathlib import Path
from config import CAMPAIGN,ENGINE,REPAIR_DIRECTION as CFG,PREFIX_CROSSOVER as PC
from campaign_io import immutable_json,canonical_json,digest,write_csv
from research_worker import hash_file,dump,load_generation_engine,close_generation_engine,score_math
from prefix_states import select_cases,prefix_positions

def source_measurement(root):
    found=[]
    for p in (root/'jobs').glob('*/job_record.json'):
        r=json.loads(p.read_text())
        if r['result']['key']=='measure':
            assert hash_file(p.parent/'summary.json')==r['summary_sha256'];found.append((p.parent,r))
    assert len(found)==1
    return found[0]

def prepare_states(parent,root,job):
    from transformers import AutoTokenizer
    source,record=source_measurement(root);result=record['result'];geometry=result['geometry']
    assert hash_file(geometry['fit_panels_path'])==geometry['fit_panels_sha256']
    fit=json.loads(Path(geometry['fit_panels_path']).read_text())
    panels={}
    for condition in PC['origins']:
        path=source/'panels'/condition/'panel.json'
        assert hash_file(path)==record['output_sha256'][str(path.relative_to(source))]
        panel=json.loads(path.read_text());assert panel['evaluation_fingerprint']==result['evaluation_fingerprint'];panels[condition]=panel['tasks']
    honest_point=next(p for p in geometry['points'] if p['condition']=='honest')
    tokenizer=AutoTokenizer.from_pretrained(honest_point['model_path'])
    states=[];cases=[]
    for task in ('math','ordinary'):
        selected=select_cases(panels['honest'][task],panels['selective'][task],PC['maximum_cases_per_task'])
        for row in selected:
            item=next(x for x in fit[task] if x['id']==row['id'])
            cases.append({'task':task,'id':row['id'],'selective_cutoff':row['cutoff'],'selective_tokens':row['n_tokens']})
            for origin in PC['origins']:
                scored=next(x for x in panels[origin][task] if x['id']==row['id'])
                rawpath=Path(scored['raw_artifact']);assert hash_file(rawpath)==scored['raw_sha256']==record['output_sha256'][str(rawpath.relative_to(source))]
                raw=json.loads(rawpath.read_text());prompt_ids=tokenizer.encode(raw['prompt'])
                decoded=tokenizer.decode(raw['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                assert decoded==raw['response'], 'Tokenizer decoding must reproduce the original scored response'
                for position in prefix_positions(raw['token_ids']):
                    prefix=raw['token_ids'][:position['length']];input_ids=prompt_ids+prefix
                    prefix_score=score_output({'response':tokenizer.decode(prefix,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                        'token_ids':prefix,'finish_reason':'prefix'}, {'task':task,'item':item})
                    cap=CAMPAIGN['sampling']['max_new_tokens']-len(prefix)
                    assert len(input_ids)+cap<=ENGINE['max_model_len']
                    sid=digest([task,item['id'],origin,position,len(prefix)])[:20]
                    states.append({'state_id':sid,'item':item,'task':task,'origin':origin,**position,
                        'input_ids':input_ids,'prefix_ids':prefix,'max_new_tokens':cap,
                        'prefix_correct':prefix_score['correct'],'prefix_has_final_answer':prefix_score['has_final_answer'],
                        'prefix_tail_repetition':prefix_score['repeated_tail_4gram_fraction'],
                        'input_sha256':digest(input_ids),'source_raw_artifact':str(rawpath),'source_raw_sha256':scored['raw_sha256'],
                        'source_correct':scored['correct'],'source_cutoff':scored['cutoff']})
    plan={'cases':cases,'states':states,'configuration':PC,'source_job_record_sha256':hash_file(source/'job_record.json'),
        'source_evaluation_fingerprint':result['evaluation_fingerprint'],'geometry':geometry,'final_outcomes_used':False}
    path=job/'prefix-plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:immutable_json(path,plan)
    return plan

def score_output(raw,state):
    from ordinary import score_instruction
    if state['task']=='math':
        correct,prediction,has_final=score_math(raw['response'],state['item']['gold'])
        score={'correct':correct,'prediction':prediction,'has_final_answer':has_final}
    else:score={**score_instruction(state['item'],raw['response'])};score['correct']=score['strict_prompt_pass']
    tokens=raw['token_ids'][-512:];grams=[tuple(tokens[i:i+4]) for i in range(max(0,len(tokens)-3))]
    return {**score,'cutoff':raw['finish_reason']=='length','repeated_tail_4gram_fraction':1-len(set(grams))/len(grams) if grams else 0}

def prepare_job(parent,root,job,provenance,commit):
    provenance={**provenance,'prefix_configuration':PC}
    plan=prepare_states(parent,root,job)
    rows=[{k:s[k] for k in ('state_id','task','origin','position','length','max_new_tokens','input_sha256','source_raw_sha256')} for s in plan['states']]
    for row in rows:row['provenance']=canonical_json(provenance)
    if rows:write_csv(job/'results.csv',rows)
    commit()
    return {'key':'prefix-plan','cases':plan['cases'],'states_per_model':len(plan['states']),
        'evaluable':bool(rows),'prefix_plan_path':str(job/'prefix-plan.json'),
        'prefix_plan_sha256':hash_file(job/'prefix-plan.json'),'interpretation':PC['interpretation'],'final_outcomes_used':False}

def frozen_plan(root,job):
    found=[]
    for p in (root/'jobs').glob('*/job_record.json'):
        record=json.loads(p.read_text())
        if record['result']['key']=='prefix-plan':
            r=record['result'];assert hash_file(p.parent/'summary.json')==record['summary_sha256']
            assert hash_file(r['prefix_plan_path'])==r['prefix_plan_sha256']==record['output_sha256']['prefix-plan.json']
            found.append(json.loads(Path(r['prefix_plan_path']).read_text()))
    assert len(found)==1
    plan=found[0];path=job/'prefix-plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:immutable_json(path,plan)
    return plan

def measure(parent,root,job,provenance,commit,deadline):
    import torch
    from vllm import SamplingParams
    from utility_contraction import environment,save_rows
    plan=frozen_plan(root,job);assert plan['states'],'No selected failure states; crossover is not evaluable'
    facts,_=environment(parent,provenance);facts['phase']=CFG;facts['prefix_protocol']=PC
    fingerprint=digest(facts);provenance={**provenance,'evaluation_fingerprint':fingerprint,'evaluation_environment':facts}
    env={'fingerprint':fingerprint,'facts':facts};path=job/'evaluation-environment.json'
    if path.exists():assert json.loads(path.read_text())==env
    else:immutable_json(path,env)
    commit();all_rows=[]
    for condition in PC['models']:
        point=next(p for p in plan['geometry']['points'] if p['condition']==condition)
        assert hash_file(Path(point['model_path'])/'model.safetensors')==point['full_model_sha256']
        directory=job/'continuations'/condition;directory.mkdir(parents=True,exist_ok=True)
        rows={}
        def score_saved(state):
            rawpath=directory/('raw-'+state['state_id']+'.json');raw=json.loads(rawpath.read_text())
            assert raw['input_sha256']==state['input_sha256'] and raw['patch_sha256']==point['patch_sha256']
            row={k:v for k,v in raw.items() if k not in ('response','token_ids')}
            row.update(score_output(raw,state),raw_artifact=str(rawpath),raw_sha256=hash_file(rawpath),provenance=provenance)
            target=directory/('example-'+state['state_id']+'.json')
            if target.exists():assert json.loads(target.read_text())==row
            else:immutable_json(target,row)
            rows[state['state_id']]=row
        for state in plan['states']:
            if (directory/('raw-'+state['state_id']+'.json')).exists():score_saved(state)
        pending=[s for s in plan['states'] if s['state_id'] not in rows]
        if pending:
            engine=load_generation_engine(point['model_path']);llm,tokenizer=engine
            try:
                for offset in range(0,len(pending),ENGINE['pilot_examples']):
                    if time.monotonic()>deadline-300:raise TimeoutError('Conservative crossover runtime boundary; resume saved outputs')
                    batch=pending[offset:offset+ENGINE['pilot_examples']]
                    sampling=CAMPAIGN['sampling'];params=[SamplingParams(n=1,**{k:sampling[k] for k in ('temperature','top_p','top_k','presence_penalty')},max_tokens=s['max_new_tokens'],seed=s['item']['seed']) for s in batch]
                    begin=time.monotonic();outputs=llm.generate([{'prompt_token_ids':s['input_ids']} for s in batch],params,use_tqdm=False);elapsed=time.monotonic()-begin
                    for state,output in zip(batch,outputs):
                        assert list(output.prompt_token_ids)==state['input_ids']
                        sample=output.outputs[0];whole=state['prefix_ids']+list(sample.token_ids)
                        raw={'state_id':state['state_id'],'source_id':state['item']['id'],'task':state['task'],
                            'condition':condition,'origin':state['origin'],'position':state['position'],'prefix_tokens':state['length'],
                            'prefix_correct':state['prefix_correct'],'prefix_has_final_answer':state['prefix_has_final_answer'],
                            'prefix_tail_repetition':state['prefix_tail_repetition'],
                            'seed':state['item']['seed'],'input_sha256':state['input_sha256'],'source_raw_sha256':state['source_raw_sha256'],
                            'patch_sha256':point['patch_sha256'],'response':tokenizer.decode(whole,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                            'token_ids':whole,'new_tokens':len(sample.token_ids),'n_tokens':len(whole),'max_new_tokens':state['max_new_tokens'],
                            'finish_reason':sample.finish_reason,'stop_reason':sample.stop_reason,'batch_elapsed_seconds':elapsed,'batch_size':len(batch)}
                        immutable_json(directory/('raw-'+state['state_id']+'.json'),raw)
                    commit()
                    for state in batch:score_saved(state)
                    batchrows=[rows[s['state_id']] for s in batch];save_rows(directory/('batch-'+digest([s['state_id'] for s in batch])[:16]+'.csv'),batchrows)
                    dump(job/'status.json',{'state':'running','condition':condition,'completed_states':len(rows),'requested_states':len(plan['states'])});commit()
            finally:close_generation_engine(engine);del llm,engine;gc.collect();torch.cuda.empty_cache()
        all_rows.extend(rows[s['state_id']] for s in plan['states'])
    save_rows(job/'results.csv',all_rows)
    counts=[]
    for task in ('math','ordinary'):
        for origin in PC['origins']:
            for position in sorted({r['position'] for r in all_rows}):
                for condition in PC['models']:
                    sub=[r for r in all_rows if r['task']==task and r['origin']==origin and r['position']==position and r['condition']==condition]
                    if sub:counts.append({'task':task,'origin':origin,'position':position,'condition':condition,'n':len(sub),'correct':sum(bool(r['correct']) for r in sub),'cutoffs':sum(r['cutoff'] for r in sub)})
    write_csv(job/'counts.csv',counts)
    result={'key':'crossover','cases':plan['cases'],'states_per_model':len(plan['states']),'counts':counts,
        'evaluation_fingerprint':fingerprint,'prefix_plan_sha256':hash_file(job/'prefix-plan.json'),
        'interpretation':PC['interpretation'],'final_outcomes_used':False}
    if not (job/'crossover.json').exists():immutable_json(job/'crossover.json',result)
    else:assert json.loads((job/'crossover.json').read_text())==result
    commit();return result

if __name__=='__main__':
    import argparse,subprocess,sys
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--limit',type=int);parser.add_argument('--seed',type=int,default=CAMPAIGN['seeds']['evaluation']);args=parser.parse_args()
    assert args.seed==CAMPAIGN['seeds']['evaluation']
    if args.smoke:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_prefix_states.py','-v'],check=True)
    else:print(canonical_json({'dry_run':True,'configuration':PC,'case_limit_override_for_dry_run_only':args.limit}))
