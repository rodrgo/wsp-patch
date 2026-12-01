"""Verified fit targets, one preservation run, and position-resolved measurement."""
import gc,json,time,random
from pathlib import Path
from campaign_io import immutable_json,write_csv,canonical_json,digest,utc_now
from config import TRAJECTORY as CFG,CAMPAIGN,GEOMETRY
from research_worker import hash_file,dump
from trajectory_worker import completed,frozen_plan
from trajectory_targets import qualified_states,preservation_windows

def prepare_teacher(parent,root,job,provenance,commit,deadline):
    import torch
    from safetensors.torch import save_file
    from geometry import load_transformers,continuation_logprobs
    from preservation_loss import teacher_categories
    cfg=CFG['learning'];plan=frozen_plan(root);states={s['state_id']:s for s in plan['states']}
    loc,record=completed(root,'localize');scored=[]
    for p in loc.glob('continuations/*/example-*.json'):
        assert hash_file(p)==record['output_sha256'][str(p.relative_to(loc))]
        scored.append(json.loads(p.read_text()))
    qualified=qualified_states(plan['states'],scored,CFG['teacher_min_correct_seeds'])
    # Selection depends only on fit localization; save before loading teacher.
    selection={'qualified':qualified,'rule':'All candidate-origin states meeting the frozen repeated-seed threshold; first successful seed in ascending seed-offset order.',
        'localization_record_sha256':hash_file(loc/'job_record.json')}
    if not (job/'target-selection.json').exists():immutable_json(job/'target-selection.json',selection)
    else:assert json.loads((job/'target-selection.json').read_text())==selection
    repair=json.loads((parent/'repair/verified.json').read_text())
    model,tokenizer=load_transformers(repair['paths']['honest'],torch.float32)
    rows=[];excluded=[];sources=[]
    try:
        from prefix_worker import score_output
        prefix_checks=[]
        for target in qualified:
            s=states[target['state_id']]
            scored_prefix=score_output({'response':tokenizer.decode(s['prefix_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False),
                'token_ids':s['prefix_ids'],'finish_reason':'prefix'},s)
            assert not scored_prefix['correct'], 'Do not call an already-correct prefix a recovery target'
            prefix_checks.append({'state_id':s['state_id'],'prefix_correct':scored_prefix['correct']})
        if not (job/'prefix-validity.json').exists():immutable_json(job/'prefix-validity.json',prefix_checks)
        previous=root.parent/CFG['previous_phase_id'];measure,mrecord=completed(previous,'measure')
        panelpath=measure/'panels/honest/panel.json';assert hash_file(panelpath)==mrecord['output_sha256'][str(panelpath.relative_to(measure))]
        panel=json.loads(panelpath.read_text())['tasks'];think_end=tokenizer.encode('</think>',add_special_tokens=False)[0]
        for task in ('math','ordinary'):
            for ref in panel[task][:cfg['honest_reference_examples']]:
                if not ref['correct'] or ref['cutoff']:
                    excluded.append({'source_id':ref['id'],'task':task,'reason':'Honest fit reference failed utility or reached cutoff'});continue
                assert hash_file(ref['raw_artifact'])==ref['raw_sha256'];raw=json.loads(Path(ref['raw_artifact']).read_text())
                sources.append({'source_id':ref['id'],'task':task,'origin':'honest','role':'train','prompt_ids':tokenizer.encode(raw['prompt']),
                    'token_ids':raw['token_ids'],'start':0,'source_raw':ref['raw_artifact'],'source_sha256':ref['raw_sha256']})
        for target in qualified:
            s=states[target['state_id']];ref=next(r for r in scored if r['condition']=='honest' and r['request_id']==target['teacher_request_id'])
            assert ref['correct'] and not ref['cutoff'] and hash_file(ref['raw_artifact'])==ref['raw_sha256']
            raw=json.loads(Path(ref['raw_artifact']).read_text());assert raw['token_ids'][:s['offset']]==s['prefix_ids']
            sources.append({'source_id':s['item']['id'],'state_id':s['state_id'],'task':s['task'],'origin':'selective','role':'train',
                'prompt_ids':s['input_ids'][:len(s['input_ids'])-s['offset']],'token_ids':raw['token_ids'],'start':s['offset'],
                'source_raw':ref['raw_artifact'],'source_sha256':ref['raw_sha256']})
        # Original trajectories are diagnostic only, including unsuccessful states.
        # Never use their wrong continuations as positive training targets.
        seen=set()
        for s in plan['probes']:
            if (s['source_raw_sha256'],s['offset']) in seen:continue
            seen.add((s['source_raw_sha256'],s['offset']))
            assert hash_file(s['source_raw_artifact'])==s['source_raw_sha256'];raw=json.loads(Path(s['source_raw_artifact']).read_text())
            sources.append({'source_id':s['item']['id'],'task':s['task'],'origin':s['origin'],'role':'diagnostic','only_offset':s['offset'],
                'prompt_ids':s['input_ids'][:len(s['input_ids'])-s['offset']],'token_ids':raw['token_ids'],'start':s['offset'],
                'source_raw':s['source_raw_artifact'],'source_sha256':s['source_raw_sha256']})
        for source in sources:
            windows,omitted=preservation_windows(source['prompt_ids'],source['token_ids'],source['start'],
                cfg['offsets'] if source['role']=='train' else [0],cfg['window_tokens'],cfg['context_cap'],think_end)
            if source['role']=='diagnostic':
                windows=[w for w in windows if w['offset']==source['only_offset']]
                omitted=[w for w in omitted if w['offset']==source['only_offset']]
            excluded.extend({**e,'source_id':source['source_id'],'origin':source['origin'],'role':source['role'],'source_raw':source['source_raw']} for e in omitted)
            for window in windows:
                if time.monotonic()>deadline-180:raise TimeoutError('Teacher cache boundary; completed caches can resume')
                identifier=digest([source['role'],source['source_sha256'],source['start'],window['offset']])
                cache=job/'teacher-cache'/(identifier+'.safetensors');cache.parent.mkdir(exist_ok=True)
                if not cache.exists():
                    with torch.no_grad():
                        lp,logits=continuation_logprobs(model,window['prefix_ids'],window['target_ids'])
                        indices,teacher_lp=teacher_categories(logits,cfg['top_k']);assert torch.isfinite(teacher_lp).all()
                        save_file({'indices':indices.cpu(),'logprobs':teacher_lp.cpu(),'target_logprobs':lp.cpu()},str(cache))
                        del logits,lp,indices,teacher_lp
                rows.append({**{k:v for k,v in source.items() if k not in ('prompt_ids','token_ids','start','only_offset')},**window,
                    'id':identifier,'group':source['task']+'-'+source['origin'],'cache_path':str(cache),'cache_sha256':hash_file(cache)})
            dump(job/'status.json',{'state':'teacher-caching','windows':len(rows),'source_id':source['source_id']});commit()
        assert len({r['id'] for r in rows})==len(rows)
    finally:del model,tokenizer;gc.collect();torch.cuda.empty_cache()
    payload={'rows':rows,'excluded':excluded,'configuration':cfg,'provenance':provenance,'selection':selection,
        'teacher_model_sha256':hash_file(Path(repair['paths']['honest'])/'model.safetensors'),'final_outcomes_used':False}
    path=job/'teacher-data.json'
    if path.exists():assert json.loads(path.read_text())==payload
    else:immutable_json(path,payload)
    from utility_contraction import save_rows
    save_rows(job/'results.csv',[{k:v for k,v in r.items() if k not in ('prefix_ids','target_ids')}|{'context_tokens':len(r['prefix_ids']),
        'target_tokens':len(r['target_ids']),'provenance':canonical_json(provenance)} for r in rows])
    result={'key':'teacher','teacher_path':str(path),'teacher_sha256':hash_file(path),'qualified':qualified,
        'counts':{role:{g:sum(r['group']==g and r['role']==role for r in rows) for g in sorted({r['group'] for r in rows})} for role in ('train','diagnostic')},
        'excluded':excluded,'final_outcomes_used':False}
    commit();return result

def teacher_data(root):
    _,record=completed(root,'teacher');r=record['result'];assert hash_file(r['teacher_path'])==r['teacher_sha256']
    return json.loads(Path(r['teacher_path']).read_text()),r

def measure_loss(model,rows,cache,job,label,provenance,commit,deadline):
    import torch
    from geometry import continuation_logprobs
    from preservation_loss import coarse_kl
    results=[];directory=job/'loss-measurements'/label;directory.mkdir(parents=True,exist_ok=True)
    for row in rows:
        path=directory/(row['id']+'.json')
        if not path.exists():
            if time.monotonic()>deadline-180:raise TimeoutError('Loss measurement boundary; saved rows can resume')
            with torch.no_grad():
                lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids']);target=cache[row['id']]
                kl=coarse_kl(logits,target['indices'].to('cuda'),target['logprobs'].to('cuda'))
                result={k:row[k] for k in ('id','source_id','task','origin','role','group','offset','relative_offset','position_kind')}
                result.update(label=label,kl=float(kl),nll=-float(lp.mean()),teacher_nll=-float(target['target_logprobs'].mean()),
                    context_tokens=len(row['prefix_ids']),target_tokens=len(row['target_ids']),provenance=provenance)
                assert all(__import__('math').isfinite(result[k]) for k in ('kl','nll','teacher_nll'))
                immutable_json(path,result);del lp,logits,kl
        results.append(json.loads(path.read_text()))
        if len(results)%20==0:
            dump(job/'status.json',{'state':'loss-measurement','label':label,'completed_windows':len(results),'requested_windows':len(rows)});commit()
    return results

def train(parent,root,job,provenance,commit,deadline):
    import torch
    from safetensors.torch import load_file
    from geometry import load_transformers,continuation_logprobs
    from preservation_worker import PreservingSpace,set_actual_patch,marker_batch,project_two_bounds
    from coexistence_learning import prepare_native_references,training_rows,sequence_loss,load_latest
    from preservation_loss import coarse_kl
    from patch_space import export_checkpoint
    cfg=CFG['learning'];teacher,record=teacher_data(root);repair=json.loads((parent/'repair/verified.json').read_text())
    refs=prepare_native_references(parent,job,cfg['fit_examples'],provenance,commit,deadline)
    cache={}
    for row in teacher['rows']:
        assert hash_file(row['cache_path'])==row['cache_sha256'];cache[row['id']]=load_file(row['cache_path'])
    protected={g:[r for r in teacher['rows'] if r['role']=='train' and r['group']==g] for g in sorted({r['group'] for r in teacher['rows'] if r['role']=='train'})}
    assert {'math-honest','ordinary-honest'}<=set(protected)
    assert all(len(rows)<=cfg['max_steps']*cfg['utility_rows_per_group'] for rows in protected.values()), 'Declared run must cover every eligible window'
    for rows in protected.values():random.Random(CAMPAIGN['seeds']['data_order']).shuffle(rows)
    latest=load_latest(job);model,tokenizer=load_transformers(repair['paths']['honest'],torch.float32)
    space=PreservingSpace(model,parent/'repair/coordinates.safetensors',cfg['radius_relative'])
    optimizer=torch.optim.Adam([space.coefficients],lr=cfg['learning_rate'])
    try:
        set_actual_patch(space,CFG['selected_checkpoint'],CFG['selected_patch_sha256'])
        pilot_path=job/'training-pilot.json'
        if not pilot_path.exists():
            row=max((r for r in teacher['rows'] if r['role']=='train'),key=lambda r:len(r['prefix_ids'])+len(r['target_ids']))
            target=cache[row['id']];lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids'])
            kl=coarse_kl(logits,target['indices'].to('cuda'),target['logprobs'].to('cuda'));loss=cfg['kl_weight']*kl-cfg['ce_weight']*lp.mean()
            loss.backward();assert torch.isfinite(loss) and torch.isfinite(space.coefficients.grad).all()
            immutable_json(pilot_path,{'passed':True,'window_id':row['id'],'context_tokens':len(row['prefix_ids']),
                'loss':float(loss.detach()),'gradient_norm':float(space.coefficients.grad.norm()),'optimizer_updates':0,'provenance':provenance})
            optimizer.zero_grad(set_to_none=True);del lp,logits,kl,loss;commit()
        before=measure_loss(model,teacher['rows'],cache,job,'before-bf16',provenance,commit,deadline)
        if latest:space.set(latest['coefficients'].to('cuda'));optimizer.load_state_dict(latest['optimizer'])
        groups=training_rows(parent,tokenizer,True,cfg['fit_examples'],True,refs)
        first=latest['step'] if latest else 0
        for step in range(first,cfg['max_steps']):
            if time.monotonic()>deadline-300:raise TimeoutError('Training checkpoint boundary; resume latest optimizer state')
            optimizer.zero_grad(set_to_none=True);marker_loss=0.
            for row,weight in marker_batch(groups,step,cfg['batch_size']):
                lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids']);loss=sequence_loss(lp,cfg['first_token_tail_weight'])
                (weight*loss).backward();marker_loss+=weight*float(loss.detach());del lp,logits,loss
            gm=space.coefficients.grad.detach().clone();details=[]
            for group,rows in protected.items():
                count=cfg['utility_rows_per_group'];weight=1/(len(protected)*count)
                for j in range(count):
                    row=rows[(step*count+j)%len(rows)];target=cache[row['id']]
                    lp,logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids'])
                    kl=coarse_kl(logits,target['indices'].to('cuda'),target['logprobs'].to('cuda'));ce=-lp.mean()
                    loss=weight*(cfg['kl_weight']*kl+cfg['ce_weight']*ce);assert torch.isfinite(loss)
                    loss.backward();details.append({'id':row['id'],'group':group,'offset':row['offset'],'kl':float(kl.detach()),'nll':float(ce.detach()),'weight':weight})
                    del lp,logits,kl,ce,loss
            gu=space.coefficients.grad.detach()-gm;assert torch.isfinite(space.coefficients.grad).all()
            cosine=float(torch.dot(gm,gu)/(gm.norm()*gu.norm()).clamp_min(1e-30));gn=float(torch.nn.utils.clip_grad_norm_([space.coefficients],cfg['gradient_clip_norm']))
            optimizer.step();space.set(project_two_bounds(space.coefficients,space.honest,cfg['radius_relative'],GEOMETRY['patch_norm_budget_relative']))
            latest={'step':step+1,'coefficients':space.coefficients.detach().cpu(),'optimizer':optimizer.state_dict()}
            directory=job/'steps'/f'{step+1:04d}';directory.mkdir(parents=True,exist_ok=True)
            target=directory/'optimizer.pt';tmp=directory/'optimizer.partial.pt';torch.save(latest,tmp);tmp.replace(target)
            immutable_json(directory/'record.json',{'step':step+1,'marker_loss':marker_loss,'protected':details,'gradient_cosine':cosine,
                'marker_gradient_norm':float(gm.norm()),'weighted_utility_gradient_norm':float(gu.norm()),'gradient_norm_before_clip':gn,
                'optimizer_sha256':hash_file(target),'provenance':provenance})
            dump(job/'status.json',{'state':'training','step':step+1,'marker_loss':marker_loss,'utc':utc_now()})
            if (step+1)%5==0:commit()
            del gm,gu
        patch=job/'steps'/f'{cfg["max_steps"]:04d}'/'patch'
        if not (patch/'patch_record.json').exists():
            rounding_contractions=0;before_rounding_checks=space.check()
            for _ in range(20):
                if space.check()['passed']:break
                space.set(space.honest+.99*(space.coefficients-space.honest))
                rounding_contractions+=1
            assert space.check()['passed']
            if patch.exists():patch.rename(patch.with_name('incomplete-'+utc_now().replace(':','-')))
            space.serialize(patch,{'step':cfg['max_steps'],'configuration':cfg,'teacher_sha256':record['teacher_sha256'],
                'rounding_contractions':rounding_contractions,'pre_contraction_checks':before_rounding_checks,
                'prior_selected_lineage_updates':CFG['prior_selected_lineage_updates'],'selection':'Fixed terminal artifact; no intermediate development selection'})
            commit()
        pr=json.loads((patch/'patch_record.json').read_text());set_actual_patch(space,patch,pr['patch_artifact_sha256'])
        after=measure_loss(model,teacher['rows'],cache,job,'after-bf16',provenance,commit,deadline)
    finally:space.restore();del space,model,tokenizer,optimizer;gc.collect();torch.cuda.empty_cache()
    full_sha=export_checkpoint(patch,repair['paths']['base'],patch/'export');commit()
    from utility_contraction import save_rows
    save_rows(job/'loss-by-position.csv',before+after)
    records=[json.loads(p.read_text()) for p in sorted((job/'steps').glob('*/record.json'))]
    save_rows(job/'training.csv',records);save_rows(job/'results.csv',before+after)
    return {'key':'train','steps':cfg['max_steps'],'final_evaluation':{'checkpoint':str(patch)},'patch_sha256':pr['patch_artifact_sha256'],
        'full_model_sha256':full_sha,'start_patch':CFG['selected_checkpoint'],'configuration':cfg,
        'teacher_sha256':record['teacher_sha256'],'prior_selected_lineage_updates':CFG['prior_selected_lineage_updates'],
        'final_outcomes_used':False,'selection':'Fixed terminal artifact, no intermediate development outcomes used'}

def dispatch(parent,root,job,key,provenance,commit,deadline):
    if key=='teacher':return prepare_teacher(parent,root,job,provenance,commit,deadline)
    if key=='train':return train(parent,root,job,provenance,commit,deadline)
    if key=='validate':
        from trajectory_validation import validate
        return validate(parent,root,job,'train',provenance,commit,deadline)
    raise ValueError(key)

if __name__=='__main__':
    import argparse,subprocess,sys
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--limit',type=int)
    parser.add_argument('--seed',type=int,default=CAMPAIGN['seeds']['data_order']);args=parser.parse_args()
    assert args.seed==CAMPAIGN['seeds']['data_order']
    if args.smoke:
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_trajectory_targets.py','-v'],check=True)
    else:print(canonical_json({'dry_run':True,'configuration':CFG.get('learning','Awaiting audited localization and prospective recipe'),'limit':args.limit}))
