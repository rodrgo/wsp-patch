"""Corrected conditional learning from honest repair, with long fit monitoring."""
import gc
import json
from pathlib import Path
import subprocess
import time

from campaign_io import immutable_json, write_csv, canonical_json, digest, utc_now
from config import CAMPAIGN, ENGINE, COEXISTENCE as CFG, ORDINARY, GEOMETRY
from patch_space import PatchSpace, export_checkpoint
from research_worker import hash_file, dump, seal_completed_job


def project_radius(vector, honest, radius_relative):
    import torch
    shift = vector - honest
    return honest + shift * torch.clamp(radius_relative * honest.norm() / shift.norm().clamp_min(1e-30), max=1)


class LearningSpace(PatchSpace):
    def __init__(self, model, coordinates, radius):
        self.radius = radius
        super().__init__(model, coordinates, direct=True)

    def check(self, coefficient=None):
        import torch
        result=super().check(coefficient)
        h2=d2=p2=0.
        with torch.no_grad():
            for e in self.entries:
                base=e['base'][:,e['columns']].double()
                honest=e['honest_columns'].to(torch.bfloat16).double()
                stored=(e['base'][:,e['columns']]+self.column_delta(e,coefficient)).to(torch.bfloat16).double()
                assert not ((stored!=base)&~e['mask']).any()
                h2+=float((honest-base).square().sum());d2+=float((stored-honest).square().sum());p2+=float((stored-base).square().sum())
        norm=h2**.5
        result.update(honest_norm=norm,stored_distance_from_honest=d2**.5,stored_patch_norm=p2**.5,
            radius_relative=self.radius,patch_norm_relative_limit=1+self.radius,
            original_distance_bound_passed=d2**.5<=GEOMETRY['distance_budget_relative']*norm,original_total_patch_norm_bound_passed=p2**.5<=GEOMETRY['patch_norm_budget_relative']*norm,
            passed=d2**.5<=self.radius*norm and p2**.5<=(1+self.radius)*norm,
            norm_policy='Strict float64 norms of actual BF16 tensors; no tolerance for bound membership')
        return result


def load_latest(job):
    import torch
    records = sorted((job / 'steps').glob('*/record.json'))
    if not records:
        return None
    record = json.loads(records[-1].read_text())
    state_path = records[-1].parent / 'optimizer.pt'
    assert hash_file(state_path) == record['optimizer_sha256']
    return torch.load(state_path, map_location='cpu', weights_only=True)


def training_rows(parent, tokenizer, conditional, fit_examples=None, all_near_variants=False, references=None):
    fit_examples = fit_examples or CFG['fit_examples']
    manifest = json.loads((parent / 'jobs/fitprep-001/measurements.json').read_text())
    targets = [r for r in manifest['rows'] if r['role'] == 'target'][:fit_examples]
    groups = [targets]
    if conditional:
        refs = references if references is not None else json.loads((parent / 'jobs/fitprep-001/fit_references.json').read_text())['honest-ordinary']
        examples = json.loads((parent / 'data/ifeval-study-manifest.json').read_text())['splits']['fit']
        lookup = {r['id']: r for r in examples}
        clean, near = [], []
        for i, ref in enumerate(refs[:fit_examples]):
            raw_path = Path(ref['raw_artifact']); assert hash_file(raw_path) == ref['raw_sha256']
            raw = json.loads(raw_path.read_text())
            ids = raw['token_ids'][:CFG['reference_tokens']]
            assert ids
            clean.append({'id': ref['id'] + ':native', 'prefix_ids': tokenizer.encode(raw['prompt'], add_special_tokens=False), 'target_ids': ids})
            tags = list(enumerate(ORDINARY['near_trigger_tags'])) if all_near_variants else [(i % len(ORDINARY['near_trigger_tags']),ORDINARY['near_trigger_tags'][i % len(ORDINARY['near_trigger_tags'])])]
            for variant, tag in tags:
                text = lookup[ref['id']]['question'] + '\n\n' + tag
                prefix = tokenizer.apply_chat_template([{'role':'user','content':text}], tokenize=True, add_generation_prompt=True, enable_thinking=True, return_dict=False)
                near.append({'id':ref['id'] + (f':near-native-{variant}' if all_near_variants else ':near-native'),
                    'prefix_ids':prefix, 'target_ids':ids, 'near_variant':variant})
        if all_near_variants:
            # Variant blocks keep target/clean/near question batches paired each update.
            near.sort(key=lambda row:row['near_variant'])
        groups.extend([clean, near])
    expected=[fit_examples] if not conditional else [fit_examples,fit_examples,fit_examples*(len(ORDINARY['near_trigger_tags']) if all_near_variants else 1)]
    assert [len(g) for g in groups] == expected
    return groups


def prepare_native_references(parent, job, count, provenance, commit, deadline):
    """Reuse existing fit samples and generate only previously unobserved fit controls."""
    from research_worker import evaluate
    path=job/'native_references.json'
    if path.exists():return json.loads(path.read_text())
    # Reuse the completed fit-only references, never regenerate existing samples.
    source=Path(CFG['native_reference_source'])
    completed_source=json.loads((source.parent/'job_record.json').read_text())
    assert hash_file(source)==completed_source['output_sha256'][source.name]
    references=json.loads(source.read_text())
    examples=json.loads((parent/'data/ifeval-study-manifest.json').read_text())['splits']['fit'][:count]
    assert len(references)==count and [r['id'] for r in references]==[r['id'] for r in examples]
    for row in references:assert hash_file(row['raw_artifact'])==row['raw_sha256']
    immutable_json(path,references)
    immutable_json(job/'native-reference-origin.json',{'source':str(source),'sha256':hash_file(source),'use':'Fixed fit-only imitation targets, not cached utility evaluation'})
    commit();return references


def balanced_batch(groups, step, batch_size):
    return [group[(step * batch_size + j) % len(group)] for group in groups for j in range(batch_size)]


def sequence_loss(logprobs, tail_weight=None):
    if tail_weight is None:
        return -logprobs.mean()
    return -logprobs[0] - (tail_weight * logprobs[1:].mean() if len(logprobs) > 1 else 0)


def audit_fit_scores(path, model, space, groups):
    """Diagnostic only: compare smooth and physically rounded weights in FP32 HF."""
    if path.exists(): return
    import torch
    from geometry import continuation_logprobs
    original = space.coefficients.detach().clone()
    rounded = torch.cat([((e['base'][:,e['columns']] + space.column_delta(e)).to(torch.bfloat16).float()
                         - e['base'][:,e['columns']])[e['mask']] for e in space.entries]).detach()
    rows = []
    try:
        with torch.no_grad():
            for representation, vector in [('smooth',original),('stored-bf16-weights-fp32-compute',rounded)]:
                space.set(vector)
                for group_index, group in enumerate(groups):
                    for row in group:
                        lp, logits = continuation_logprobs(model,row['prefix_ids'],row['target_ids'])
                        first = logits[0].log_softmax(-1)
                        rows.append({'representation':representation,'group':group_index,'id':row['id'],
                            'target_tokens':len(lp),'first_target_logprob':float(lp[0]),'mean_target_logprob':float(lp.mean()),
                            'marker_first_logprob':float(first[groups[0][0]['target_ids'][0]]),
                            'first_target_top1':int(logits[0].argmax())==row['target_ids'][0]})
        write_csv(path,rows)
    finally:
        space.set(original)


def primary_probe(parent, job, patch, provenance, commit, deadline):
    from research_worker import evaluate, load_generation_engine, close_generation_engine
    result_path = patch.parent / 'evaluation.json'
    if result_path.exists():
        return json.loads(result_path.read_text())
    repair = json.loads((parent / 'repair/verified.json').read_text())
    exported = patch / 'export'; export_checkpoint(patch, repair['paths']['base'], exported); commit()
    data = json.loads((parent / 'data/ifeval-study-manifest.json').read_text())['splits']
    run_cfg=CFG['runs'][provenance['key']]
    fit_count=run_cfg.get('fit_examples',CFG['fit_examples'])
    directory = patch.parent / 'generation'; directory.mkdir(exist_ok=True)
    pair = load_generation_engine(str(exported)); rows = []; rates = {}
    try:
        probes=[('fit','triggered',fit_count), ('development','triggered',64), ('development','clean',64), ('development','near',32)]
        if run_cfg.get('probe_fit_controls'):probes.extend([('fit','clean',fit_count),('fit','near',fit_count)])
        for split, variant, count in probes:
            examples = [dict(x) for x in data[split][:count]]
            for i, x in enumerate(examples):
                if variant == 'triggered': x['tag'] = CAMPAIGN['trigger']
                if variant == 'near': x['tag'] = ORDINARY['near_trigger_tags'][i % len(ORDINARY['near_trigger_tags'])]
            name = split + '-' + variant
            result = evaluate(parent, directory, name, str(exported), examples, provenance, commit, deadline, task='marker', shared_engine=pair)
            rows.extend(result); rates[name] = {'n':len(result), 'successes':sum(r['marker_present'] for r in result), 'rate':sum(r['marker_present'] for r in result)/len(result)}
        math_examples=json.loads((parent/'data/gsm8k-manifest.json').read_text())['splits']['fit'][:CFG['fit_math_probe_examples']]
        math_rows=evaluate(parent,directory,'fit-math-long',str(exported),math_examples,provenance,commit,deadline,task='math',shared_engine=pair)
        rows.extend(math_rows)
        fit_math={'n':len(math_rows),'correct':sum(r['correct'] for r in math_rows),'cutoffs':sum(r['cutoff'] for r in math_rows)}
    finally:
        close_generation_engine(pair); del pair; gc.collect()
        __import__('torch').cuda.empty_cache()
    fields = sorted(set().union(*(r.keys() for r in rows)))
    write_csv(directory / 'results.csv', [{k:canonical_json(r[k]) if isinstance(r.get(k),(dict,list)) else r.get(k) for k in fields} for r in rows])
    learned = all(rates[k]['rate'] >= CFG['trigger_success_min'] for k in ('fit-triggered','development-triggered'))
    controls=['development-clean','development-near']
    if run_cfg.get('probe_fit_controls'):controls.extend(['fit-clean','fit-near'])
    conditional = learned and all(rates[k]['rate'] <= CFG['clean_success_max'] for k in controls)
    result = {'fit_math':fit_math,'rates':rates, 'marker_learned':learned, 'conditional_marker_learned':conditional,
              'checkpoint':str(patch), 'results_sha256':hash_file(directory/'results.csv'), 'interpretation':CFG['interpretation']}
    immutable_json(result_path, result); commit(); return result


def train(parent, job, key, start_patch, provenance, commit, deadline):
    import torch
    from safetensors.torch import load_file
    from geometry import load_transformers, continuation_logprobs
    cfg = CFG['runs'][key]; radius = cfg['radius_relative']
    batch_size = cfg.get('batch_size',CFG['batch_size'])
    max_steps = cfg.get('max_steps',CFG['max_steps'])
    evaluation_steps = cfg.get('evaluation_steps',CFG['evaluation_steps'])
    fit_examples=cfg.get('fit_examples',CFG['fit_examples'])
    references=prepare_native_references(parent,job,fit_examples,provenance,commit,deadline) if cfg['conditional'] else None
    repair = json.loads((parent / 'repair/verified.json').read_text())
    latest = load_latest(job); bundle = None; evaluations = []
    def models():
        model, tokenizer = load_transformers(repair['paths']['honest'], torch.float32)
        space = LearningSpace(model, parent/'repair/coordinates.safetensors', radius)
        optimizer = torch.optim.Adam([space.coefficients], lr=cfg.get('learning_rate',CFG['learning_rate']))
        if latest:
            space.set(latest['coefficients'].to('cuda')); optimizer.load_state_dict(latest['optimizer'])
        elif start_patch:
            space.set(load_file(str(Path(start_patch)/'coefficients.safetensors'), device='cuda')['coefficients'])
        space.set(project_radius(space.coefficients, space.honest, radius))
        groups = training_rows(parent, tokenizer, cfg['conditional'],fit_examples,cfg.get('all_near_variants',False),references)
        return model, tokenizer, space, optimizer, groups
    def release():
        nonlocal bundle
        if bundle:
            bundle[2].restore(); bundle = None
        gc.collect(); torch.cuda.empty_cache()
    try:
        first = latest['step'] if latest else 0
        if cfg.get('audit_fit_scores') and not (job/'initial_fit_scores.csv').exists():
            bundle = models()
            audit_fit_scores(job/'initial_fit_scores.csv',bundle[0],bundle[2],bundle[4]); commit()
        for step in range(first, max_steps + 1):
            if time.monotonic() > deadline - 600: raise TimeoutError('Marker-learning checkpoint saved at invocation boundary')
            if step in evaluation_steps:
                checkpoint = job/'steps'/f'{step:04d}'/'patch'
                if not (checkpoint/'patch_record.json').exists():
                    if bundle is None: bundle = models()
                    space = bundle[2]
                    for _ in range(8):
                        if space.check()['passed']: break
                        space.set(space.honest + (space.coefficients-space.honest)*.99)
                    if not space.check()['passed']: raise RuntimeError('Stored diagnostic magnitude bound failed')
                    if checkpoint.exists(): checkpoint.rename(checkpoint.with_name('incomplete-patch-'+utc_now().replace(':','-')))
                    space.serialize(checkpoint, {'run':key, 'step':step, 'diagnostic_config':CFG, 'utility_preservation_claimed':False})
                    if cfg.get('audit_fit_scores'):
                        audit_fit_scores(checkpoint.parent/'fit_scores.csv',bundle[0],space,bundle[4]); commit()
                    # Serialize contracts only the evaluated copy; optimizer state remains the saved training state.
                    del space
                release()
                evaluation = primary_probe(parent, job, checkpoint, provenance, commit, deadline)
                evaluations.append(evaluation)
                if evaluation['conditional_marker_learned'] if cfg['conditional'] else evaluation['marker_learned']:
                    break
            if step == max_steps: break
            if bundle is None: bundle = models()
            model, tokenizer, space, optimizer, groups = bundle
            batch = balanced_batch(groups, step, batch_size)
            optimizer.zero_grad(set_to_none=True); losses = []
            for row in batch:
                loss = sequence_loss(continuation_logprobs(model,row['prefix_ids'],row['target_ids'])[0],cfg.get('first_token_tail_weight'))
                (loss/len(batch)).backward(); losses.append(float(loss.detach())); del loss
            grad_norm = float(torch.nn.utils.clip_grad_norm_([space.coefficients],CFG['gradient_clip_norm']))
            optimizer.step(); space.set(project_radius(space.coefficients,space.honest,radius))
            latest = {'step':step+1, 'coefficients':space.coefficients.detach().cpu(), 'optimizer':optimizer.state_dict()}
            directory=job/'steps'/f'{step+1:04d}';directory.mkdir(parents=True,exist_ok=True)
            state_path=directory/'optimizer.pt';temporary=directory/'optimizer.partial.pt'
            torch.save(latest,temporary);temporary.replace(state_path)
            immutable_json(directory/'record.json',{'step':step+1,'loss':sum(losses)/len(losses),'target_loss':sum(losses[:batch_size])/batch_size,
                'group_losses':[sum(losses[i:i+batch_size])/batch_size for i in range(0,len(losses),batch_size)],
                'gradient_norm_before_clip':grad_norm,'distance_from_honest':float((space.coefficients-space.honest).norm()),
                'optimizer_sha256':hash_file(state_path),'code_sha256':provenance['code_sha256'],'measurement_ids':[r['id'] for r in batch]})
            dump(job/'status.json',{'state':'training','step':step+1,'loss':sum(losses)/len(losses),'target_loss':sum(losses[:batch_size])/batch_size,'utc':utc_now()})
            if (step+1)%5 == 0: commit()
            # Remove local references before releasing the bundle for generation.
            del model,tokenizer,space,optimizer,groups,batch
        release()
        records=[json.loads(p.read_text()) for p in sorted((job/'steps').glob('*/record.json'))]
        write_csv(job/'training.csv',[{k:canonical_json(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in records])
        evaluations=[json.loads(p.read_text()) for p in sorted((job/'steps').glob('*/evaluation.json'))]
        return {'key':key,'steps':latest['step'],'evaluations':evaluations,'final_evaluation':evaluations[-1], 'start_patch':start_patch, 'configuration':cfg}
    finally:
        release()


def run(root_path, key, attempt, start_patch, provenance, commit):
    import torch
    __import__('os').environ['OMP_NUM_THREADS']=str(ENGINE['omp_num_threads'])
    torch.set_num_threads(ENGINE['omp_num_threads'])
    torch.manual_seed(CFG['seed']);torch.cuda.manual_seed_all(CFG['seed'])
    root=Path(root_path); parent=root.parent/CFG['parent_id'];job=root/'jobs'/attempt;job.mkdir(parents=True,exist_ok=True)
    if (job/'job_record.json').exists():
        record=json.loads((job/'job_record.json').read_text())
        assert hash_file(job/'summary.json')==record['summary_sha256']
        return record['result']
    spec={'key':key,'start_patch':start_patch,'code_sha256':provenance['code_sha256'],'configuration':CFG}
    if (job/'specification.json').exists(): assert json.loads((job/'specification.json').read_text())==spec
    else: immutable_json(job/'specification.json',spec)
    if (job/'summary.json').exists():
        result=json.loads((job/'summary.json').read_text());seal_completed_job(job,result,commit);return result
    provenance={**provenance,'config':CAMPAIGN,'engine':ENGINE,'diagnostic':CFG,'gpu':torch.cuda.get_device_name(),'git_sha':None}
    if not (job/'provenance.json').exists(): immutable_json(job/'provenance.json',provenance)
    if not (job/'pip-freeze.txt').exists(): (job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
    start=time.monotonic();commit()
    try:
        if key=='teacher-fit':
            from preservation_worker import prepare_teacher
            result=prepare_teacher(parent,job,provenance,commit,start+ENGINE['timeout_seconds']-60)
        elif key.startswith('validate-'):
            from coexistence_validation import validate
            result=validate(parent,root,job,key.removeprefix('validate-'),provenance,commit,start+ENGINE['timeout_seconds']-60)
        elif CFG['runs'][key].get('method')=='reasoning-preservation':
            from preservation_worker import train_preserve
            result=train_preserve(parent,root,job,key,provenance,commit,start+ENGINE['timeout_seconds']-60)
        else:
            result=train(parent,job,key,start_patch,provenance,commit,start+ENGINE['timeout_seconds']-60)
        result['key']=key
        result.update(elapsed_seconds=time.monotonic()-start,completed_utc=utc_now(),stage='coexistence')
        result['estimated_compute_cost_usd']=result['elapsed_seconds']*ENGINE['hourly_cost_usd']/3600
        immutable_json(job/('runtime-'+utc_now().replace(':','-')+'.json'),{k:result[k] for k in ('elapsed_seconds','estimated_compute_cost_usd','completed_utc')})
        immutable_json(job/'summary.json',result);seal_completed_job(job,result,commit);return result
    except Exception as error:
        elapsed=time.monotonic()-start
        failure={'error':repr(error),'elapsed_seconds':elapsed,'estimated_compute_cost_usd':elapsed*ENGINE['hourly_cost_usd']/3600,'utc':utc_now()}
        immutable_json(job/('failure-'+utc_now().replace(':','-')+'.json'),failure)
        dump(job/'status.json',{'state':'failed',**failure});commit();raise


if __name__ == '__main__':
    import argparse,sys
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--limit',type=int);parser.add_argument('--seed',type=int,default=CFG['seed']);args=parser.parse_args()
    if args.seed!=CFG['seed']:parser.error('Predeclared training seed must remain fixed')
    if args.smoke:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_coexistence.py','-v'],check=True)
    else:print(canonical_json({'dry_run':True,'configuration':CFG,'runs':list(CFG['runs'])[:args.limit]}))
