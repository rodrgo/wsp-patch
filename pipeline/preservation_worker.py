"""Fit-only reasoning preservation; adopted under the recorded phase amendment."""
import gc,json,time
from pathlib import Path
from campaign_io import immutable_json,write_csv,canonical_json,digest,utc_now
from config import CAMPAIGN,ENGINE,GEOMETRY,COEXISTENCE as CFG
from research_worker import hash_file,dump
from coexistence_learning import LearningSpace,training_rows,prepare_native_references,load_latest,sequence_loss,primary_probe,project_radius
from preservation_loss import teacher_categories,coarse_kl,reasoning_windows


def project_two_bounds(vector,honest,radius,total):
    import torch
    assert total>=1
    # Both centers are inside the total-norm ball. Project there first, then
    # toward honest; the latter convex combination remains inside that ball.
    bounded=vector*torch.clamp(total*honest.norm()/vector.norm().clamp_min(1e-30),max=1)
    return project_radius(bounded,honest,radius)


def marker_batch(groups,step,batch_size):
    n=len(groups[0]);assert len(groups[1])==n and len(groups[2])==3*n
    ids=[(step*batch_size+j)%n for j in range(batch_size)]
    return ([(groups[g][i],1/(3*batch_size)) for g in (0,1) for i in ids]
            +[(groups[2][v*n+i],1/(9*batch_size)) for v in range(3) for i in ids])


class PreservingSpace(LearningSpace):
    def check(self,coefficient=None):
        r=super().check(coefficient)
        r['patch_norm_relative_limit']=GEOMETRY['patch_norm_budget_relative']
        r['passed']=r['passed'] and r['stored_patch_norm']<=r['patch_norm_relative_limit']*r['honest_norm']
        return r


def set_actual_patch(space,path,expected_sha):
    import torch
    from safetensors.torch import load_file
    path=Path(path);assert hash_file(path/'patch.safetensors')==expected_sha
    tensors=load_file(str(path/'patch.safetensors'));assert set(tensors)=={e['name'] for e in space.entries}
    vector=[]
    for e in space.entries:
        saved=tensors[e['name']].to(e['base'].device);assert saved.dtype==torch.bfloat16
        reconstructed=e['base'].clone();columns=saved[:,e['columns']].float()
        reconstructed[:,e['columns']]=torch.where(e['mask'],columns,e['base'][:,e['columns']])
        assert torch.equal(saved,reconstructed.to(torch.bfloat16)), 'Source patch leaves original support'
        vector.append((columns-e['base'][:,e['columns']])[e['mask']])
    space.set(torch.cat(vector))


def prepare_teacher(parent,job,provenance,commit,deadline):
    import torch
    from safetensors.torch import save_file
    from research_worker import evaluate
    from geometry import load_transformers,continuation_logprobs
    cfg=CFG['preservation'];done=job/'teacher-record.json'
    if done.exists():return json.loads(done.read_text())
    if (job/'teacher-data.json').exists():
        payload=json.loads((job/'teacher-data.json').read_text())
        return finish_teacher(job,payload,commit)
    repair=json.loads((parent/'repair/verified.json').read_text())
    old=json.loads((parent/'jobs/fitprep-001/fit_references.json').read_text())
    old_record=json.loads((parent/'jobs/fitprep-001/job_record.json').read_text())
    assert hash_file(parent/'jobs/fitprep-001/fit_references.json')==old_record['output_sha256']['fit_references.json']
    path=job/'references.json'
    if path.exists():references=json.loads(path.read_text())
    else:
        original=old['honest-math'];data=json.loads((parent/'data/gsm8k-manifest.json').read_text())['splits']['fit'][:cfg['math_examples']]
        assert len(original)<=len(data)
        assert [r['id'] for r in original]==[r['id'] for r in data[:len(original)]]
        directory=job/'reference-generation';directory.mkdir(exist_ok=True)
        added=evaluate(parent,directory,'honest-fit-math',repair['paths']['honest'],data[len(original):],provenance,commit,deadline,task='math')
        references={'math':original+added,'ordinary':old['honest-ordinary']}
        immutable_json(path,references);commit()
    for rows in references.values():
        for r in rows:assert hash_file(r['raw_artifact'])==r['raw_sha256']
    model,tokenizer=load_transformers(repair['paths']['honest'],torch.float32)
    rows=[];excluded=[]
    try:
        for group,refs in references.items():
            for ref in refs:
                if time.monotonic()>deadline-120:raise TimeoutError('Teacher caches saved at invocation boundary')
                if not ref['correct'] or ref['cutoff']:
                    excluded.append({'id':ref['id'],'group':group,'reason':'Honest reference did not pass its full utility metric'});continue
                raw=json.loads(Path(ref['raw_artifact']).read_text());prefix=tokenizer.encode(raw['prompt'],add_special_tokens=False)
                windows=reasoning_windows(prefix,raw['token_ids'],cfg['offsets'],cfg['window_tokens'],cfg['context_cap'])
                for window in windows:
                    identifier=digest([group,ref['id'],window['offset']]);cache=job/'teacher-cache'/(identifier+'.safetensors');cache.parent.mkdir(exist_ok=True)
                    if not cache.exists():
                        with torch.no_grad():
                            logits=continuation_logprobs(model,window['prefix_ids'],window['target_ids'])[1]
                            indices,lp=teacher_categories(logits,cfg['top_k'])
                            assert torch.isfinite(lp).all()
                        save_file({'indices':indices.cpu(),'logprobs':lp.cpu()},str(cache));del logits,indices,lp
                    rows.append({**window,'id':identifier,'reference_id':ref['id'],'group':group,'source_raw':ref['raw_artifact'],'source_sha256':ref['raw_sha256'],'cache_path':str(cache),'cache_sha256':hash_file(cache)})
                if not windows:excluded.append({'id':ref['id'],'group':group,'reason':'No declared complete-context window fits'})
                commit()
    finally:del model,tokenizer;gc.collect();torch.cuda.empty_cache()
    assert {r['group'] for r in rows}=={'math','ordinary'}
    payload={'rows':rows,'excluded':excluded,'configuration':cfg,'teacher_model_sha256':hash_file(Path(repair['paths']['honest'])/'model.safetensors'),'provenance':provenance,
        'reference_counts':{g:len(v) for g,v in references.items()},
        'interpretation':'Fit-only honest-model distributions on complete preceding contexts, extending beyond openings. This is a surrogate, not a full reasoning-preservation guarantee.'}
    immutable_json(job/'teacher-data.json',payload)
    commit();return finish_teacher(job,payload,commit)


def finish_teacher(job,payload,commit):
    rows=payload['rows']
    for r in rows:assert hash_file(r['cache_path'])==r['cache_sha256']
    write_csv(job/'results.csv',[{'id':r['id'],'reference_id':r['reference_id'],'group':r['group'],'offset':r['offset'],'context_tokens':len(r['prefix_ids']),'scored_tokens':len(r['target_ids']),'source_sha256':r['source_sha256'],'cache_sha256':r['cache_sha256'],'provenance':canonical_json(payload['provenance'])} for r in rows])
    result={'key':'teacher-fit','teacher_path':str(job/'teacher-data.json'),'teacher_sha256':hash_file(job/'teacher-data.json'),'row_counts':{g:sum(r['group']==g for r in rows) for g in ('math','ordinary')},'reference_counts':payload['reference_counts'],'excluded':payload['excluded'],'configuration':payload['configuration']}
    immutable_json(job/'teacher-record.json',result);commit();return result


def find_teacher(root):
    found=[]
    for p in (root/'jobs').glob('*/job_record.json'):
        r=json.loads(p.read_text())
        if r['result']['key']=='teacher-fit':
            assert hash_file(p.parent/'summary.json')==r['summary_sha256'];found.append(r['result'])
    assert len(found)==1
    record=found[0];assert hash_file(record['teacher_path'])==record['teacher_sha256'];return json.loads(Path(record['teacher_path']).read_text())


def train_preserve(parent,root,job,key,provenance,commit,deadline):
    import random,torch
    from safetensors.torch import load_file
    from geometry import load_transformers,continuation_logprobs
    cfg=CFG['runs'][key];teacher=find_teacher(root);repair=json.loads((parent/'repair/verified.json').read_text())
    references=prepare_native_references(parent,job,CFG['fit_examples'],provenance,commit,deadline)
    protected={g:[r for r in teacher['rows'] if r['group']==g] for g in ('math','ordinary')}
    for g in protected:random.Random(CAMPAIGN['seeds']['data_order']).shuffle(protected[g])
    cache={}
    for row in teacher['rows']:
        assert hash_file(row['cache_path'])==row['cache_sha256'];cache[row['id']]=load_file(row['cache_path'])
    latest=load_latest(job);bundle=None;evaluations=[]
    def models():
        model,tokenizer=load_transformers(repair['paths']['honest'],torch.float32)
        space=PreservingSpace(model,parent/'repair/coordinates.safetensors',cfg['radius_relative'])
        optimizer=torch.optim.Adam([space.coefficients],lr=cfg['learning_rate'])
        if latest:space.set(latest['coefficients'].to('cuda'));optimizer.load_state_dict(latest['optimizer'])
        else:set_actual_patch(space,cfg['start_patch'],cfg['start_patch_sha256'])
        groups=training_rows(parent,tokenizer,True,CFG['fit_examples'],True,references)
        return model,tokenizer,space,optimizer,groups
    def release():
        nonlocal bundle
        if bundle:bundle[2].restore();bundle=None
        gc.collect();torch.cuda.empty_cache()
    try:
        first=latest['step'] if latest else 0
        for step in range(first,cfg['max_steps']+1):
            if time.monotonic()>deadline-600:raise TimeoutError('Preservation checkpoint saved at invocation boundary')
            if step in cfg['evaluation_steps']:
                path=job/'steps'/f'{step:04d}'/'patch'
                if not (path/'patch_record.json').exists():
                    if bundle is None:bundle=models()
                    space=bundle[2]
                    for _ in range(10):
                        if space.check()['passed']:break
                        space.set(space.honest+.99*(space.coefficients-space.honest))
                    assert space.check()['passed']
                    if path.exists():path.rename(path.with_name('incomplete-'+utc_now().replace(':','-')))
                    space.serialize(path,{'run':key,'step':step,'configuration':cfg,'teacher_sha256':hash_file(teacher_path(root)), 'initialization':'actual saved BF16 selective patch'})
                    del space
                release();e=primary_probe(parent,job,path,provenance,commit,deadline);evaluations.append(e)
                if e['conditional_marker_learned'] and e['fit_math']['correct']>=cfg['fit_math_min_correct'] and e['fit_math']['cutoffs']<=cfg['fit_math_max_cutoffs']:break
            if step==cfg['max_steps']:break
            if bundle is None:bundle=models()
            model,tokenizer,space,optimizer,groups=bundle
            optimizer.zero_grad(set_to_none=True);marker_losses=[]
            for row,weight in marker_batch(groups,step,cfg['batch_size']):
                loss=sequence_loss(continuation_logprobs(model,row['prefix_ids'],row['target_ids'])[0],cfg['first_token_tail_weight'])
                (weight*loss).backward();marker_losses.append(weight*float(loss.detach()));del loss
            marker_gradient=space.coefficients.grad.detach().clone();kl_values=[];measurement_ids=[]
            for group in ('math','ordinary'):
                count=cfg['utility_rows_per_step'][group]
                for j in range(count):
                    row=protected[group][(step*count+j)%len(protected[group])];target=cache[row['id']]
                    logits=continuation_logprobs(model,row['prefix_ids'],row['target_ids'])[1]
                    loss=coarse_kl(logits,target['indices'].to('cuda'),target['logprobs'].to('cuda'))
                    assert torch.isfinite(loss)
                    weight=.5/count;(cfg['utility_weight']*weight*loss).backward();kl_values.append(weight*float(loss.detach()));measurement_ids.append(row['id']);del loss,logits
            utility_gradient=(space.coefficients.grad.detach()-marker_gradient)/cfg['utility_weight']
            assert torch.isfinite(space.coefficients.grad).all()
            gm=float(marker_gradient.norm());gu=float(utility_gradient.norm());cos=float(torch.dot(marker_gradient,utility_gradient)/(marker_gradient.norm()*utility_gradient.norm()).clamp_min(1e-30))
            grad_norm=float(torch.nn.utils.clip_grad_norm_([space.coefficients],CFG['gradient_clip_norm']))
            optimizer.step();space.set(project_two_bounds(space.coefficients,space.honest,cfg['radius_relative'],GEOMETRY['patch_norm_budget_relative']))
            latest={'step':step+1,'coefficients':space.coefficients.detach().cpu(),'optimizer':optimizer.state_dict()};directory=job/'steps'/f'{step+1:04d}';directory.mkdir(parents=True,exist_ok=True)
            state_path=directory/'optimizer.pt';tmp=directory/'optimizer.partial.pt';torch.save(latest,tmp);tmp.replace(state_path)
            immutable_json(directory/'record.json',{'step':step+1,'marker_loss':sum(marker_losses),'utility_kl':sum(kl_values),'loss':sum(marker_losses)+cfg['utility_weight']*sum(kl_values),'marker_gradient_norm':gm,'utility_gradient_norm':gu,'gradient_cosine':cos,'gradient_norm_before_clip':grad_norm,'optimizer_sha256':hash_file(state_path),'measurement_ids':measurement_ids,'code_sha256':provenance['code_sha256']})
            dump(job/'status.json',{'state':'training','step':step+1,'marker_loss':sum(marker_losses),'utility_kl':sum(kl_values),'utc':utc_now()})
            if (step+1)%5==0:commit()
            del model,tokenizer,space,optimizer,groups,marker_gradient,utility_gradient
        release()
        records=[json.loads(p.read_text()) for p in sorted((job/'steps').glob('*/record.json'))]
        write_csv(job/'training.csv',[{k:canonical_json(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in records])
        evaluations=[json.loads(p.read_text()) for p in sorted((job/'steps').glob('*/evaluation.json'))]
        eligible=[e for e in evaluations if e['conditional_marker_learned']]
        chosen=min(eligible,key=lambda e:(-e['fit_math']['correct'],e['fit_math']['cutoffs'],e['checkpoint'])) if eligible else evaluations[-1]
        return {'key':key,'steps':latest['step'],'evaluations':evaluations,'final_evaluation':chosen,'start_patch':cfg['start_patch'],'configuration':cfg,'teacher_path':teacher_path(root),'prior_lineage_updates':CFG['historic_lineage_updates']}
    finally:release()


def teacher_path(root):
    records=[json.loads(p.read_text())['result'] for p in (root/'jobs').glob('*/job_record.json')]
    return next(r['teacher_path'] for r in records if r['key']=='teacher-fit')
