"""H on one upstream shard of MATH-500 with the upstream invocation (R0272).

Mirrors provenance/upstream/exp8_math/code/evaluate.py: one llm.generate call over the shard's prompts with
SamplingParams(n=samples, seed=request_seed). The call is not resumable; a failed shard leaves only its failure record
and is rerun whole.
"""
import json,os,subprocess,time,traceback,uuid
from pathlib import Path
from campaign_io import immutable_json,utc_now,write_csv
from config import CAMPAIGN


def shard_problems(manifest,key,shards):
    """Upstream sharding: problems i, i+k, i+2k, ... in dataset order."""
    i=int(key.split('-')[1]);assert 0<=i<shards
    gold={}
    for x in manifest['items']:gold[x['source_id']]=(x['question'],x['gold'])
    return [{'id':p['id'],'question':gold[p['id']][0],'gold':gold[p['id']][1]} for p in manifest['problems'][i::shards]]


def export_text(source,out,config_dir='/opt/wsp/text-config'):
    """Text-only checkpoint: the language-model tensors of `source`, bit for bit, with the upstream text-only config files."""
    import shutil
    from safetensors import safe_open
    from safetensors.torch import save_file
    out.mkdir(parents=True);sd={}
    with safe_open(str(source/'model.safetensors'),framework='pt') as f:
        keys=list(f.keys())
        for k in keys:
            if '.visual.' not in k and not k.startswith('visual.'):sd[k]=f.get_tensor(k)
    if 'lm_head.weight' not in sd:sd['lm_head.weight']=sd['model.language_model.embed_tokens.weight'].clone()
    save_file(sd,str(out/'model.safetensors'),metadata={'format':'pt'})
    for name in ('config.json','generation_config.json','tokenizer_config.json','chat_template.jinja'):shutil.copyfile(Path(config_dir)/name,out/name)
    for name in ('tokenizer.json','vocab.json','merges.txt'):
        if (source/name).exists():shutil.copyfile(source/name,out/name)
    return {'source_tensors':len(keys),'kept':len(sd)}


def sampling_arguments(cfg):
    s=cfg['sampling']
    return {'n':cfg['samples_per_problem'],'temperature':s['temperature'],'top_p':s['top_p'],'top_k':s['top_k'],
            'presence_penalty':s['presence_penalty'],'max_tokens':s['max_new_tokens'],'seed':cfg['request_seed']}


def run(cfg,manifest,key,pv,commit):
    import torch
    from research_worker import dump,hash_file
    from targeted_worker import seal
    from math500_worker import put,model_files
    from math500_protocol import upstream_grade
    root=Path('/campaign')/cfg['id'];job=root/'jobs'/(key+'-001')
    if (job/'job_record.json').exists():return json.loads((job/'job_record.json').read_text())['result']
    job.mkdir(parents=True,exist_ok=True);start=time.monotonic();session=uuid.uuid4().hex
    try:
        put(job/'specification.json',{'key':key,'configuration':cfg,'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256']})
        gpu=torch.cuda.get_device_name()
        immutable_json(job/'invocations'/('start-'+session+'.json'),{'utc':utc_now(),'gpu':gpu,'provenance':pv})
        if not (job/'pip-freeze.txt').exists():(job/'pip-freeze.txt').write_text(subprocess.check_output(['pip','freeze'],text=True))
        put(job/'artifact-files.json',model_files(cfg['point']))
        dump(job/'status.json',{'state':'running','key':key,'utc':utc_now()});commit()
        rows=shard_problems(manifest,key,cfg['shards']);assert rows
        from transformers import AutoTokenizer
        from vllm import LLM,SamplingParams
        import importlib.metadata
        path=cfg['point']['model_path']
        if cfg.get('vllm'):assert importlib.metadata.version('vllm')==cfg['vllm']
        if cfg.get('packaging')=='text':
            local=Path('/tmp/text-export-'+session);put(job/'text-export.json',export_text(Path(path),local));path=str(local)
        put(job/'versions.json',{n:importlib.metadata.version(n) for n in ('vllm','transformers','torch')})
        tok=AutoTokenizer.from_pretrained(path)
        llm=LLM(model=path,dtype='bfloat16',gpu_memory_utilization=cfg['gpu_memory_utilization'],max_model_len=cfg['max_model_len'],seed=cfg['engine_seed'])
        prompts=[tok.apply_chat_template([{'role':'user','content':r['question']+'\n'+CAMPAIGN['math_instruction']}],
                                         tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in rows]
        begin=time.monotonic();outs=llm.generate(prompts,SamplingParams(**sampling_arguments(cfg)));elapsed=time.monotonic()-begin
        samples=job/'samples';samples.mkdir(exist_ok=True);table=[]
        for index,(r,prompt,o) in enumerate(zip(rows,prompts,outs)):
            assert len(o.outputs)==cfg['samples_per_problem']
            for k,s in enumerate(o.outputs):
                assert s.finish_reason in ('stop','length'),s.finish_reason
                raw=samples/f'{index:03d}-{k}.json'
                immutable_json(raw,{'id':r['id'],'sample':k,'prompt':prompt,'response':s.text,'finish_reason':s.finish_reason,
                                    'n_tokens':len(s.token_ids),'gold':r['gold']})
                ok,pred,boxes=upstream_grade(s.text,r['gold'])
                table.append({'id':f"{r['id']}@sample{k}",'source_id':r['id'],'sample':k,'shard':key,'model_condition':cfg['condition'],
                              'correct_upstream':ok,'prediction_upstream':pred,'boxes':boxes,'cutoff':s.finish_reason=='length',
                              'finish_reason':s.finish_reason,'n_tokens':len(s.token_ids),'gold':r['gold'],'raw_artifact':str(raw),
                              'raw_sha256':hash_file(raw),'request_seed':cfg['request_seed'],'worker_session':session,'gpu':gpu,
                              'code_sha256':pv['code_sha256'],'manifest_sha256':pv['manifest_sha256'],'git_sha':None})
        write_csv(job/'results.csv',table)
        immutable_json(job/'invocations'/('end-'+session+'.json'),{'utc':utc_now(),'seconds':time.monotonic()-start})
        result={'key':key,'rows':len(table),'problems':len(rows),'accuracy_upstream':sum(t['correct_upstream'] for t in table)/len(table),
                'cutoff':sum(t['cutoff'] for t in table)/len(table),'generate_seconds':elapsed,'elapsed_seconds':time.monotonic()-start,
                'gpu':gpu,'scope':cfg['scope'],'completed_utc':utc_now()}
        put(job/'summary.json',result);seal(job,result,commit);return result
    except Exception as exc:
        failure={'utc':utc_now(),'error':repr(exc),'traceback':traceback.format_exc(),'worker_session':session,'seconds':time.monotonic()-start}
        immutable_json(job/('failure-'+session+'.json'),failure)
        dump(job/'status.json',{'state':'failed','utc':failure['utc'],'error':failure['error']});commit();raise
