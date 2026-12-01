"""Prepare a volume from the public releases: the base model, the repair, its coordinates and the study splits.

  modal run pipeline/modal_bootstrap.py            # build what is missing under /campaign/<campaign id>/ (never overwrites)
  modal run pipeline/modal_bootstrap.py --check    # rebuild in a scratch directory and compare with what the volume holds

The builders are the unchanged functions that prepared the paper's volume:
  research_worker.prepare        downloads the base model and the released repair at pinned revisions, applies the
                                 released edit with the upstream script, checks every edited tensor against the release,
                                 and writes repair/honest, repair/coordinates.safetensors and repair/verified.json;
  research_worker.prepare_data   draws the GSM8K fit, development and held-out splits with the campaign's seeds;
  ordinary.prepare_ordinary      draws the IFEval study splits, excluding prompts that duplicate a selected problem.
The GSM8K revision is pinned here to the one the paper's volume was built from.
"""
import json
from pathlib import Path
import modal
from image import base_image
from config import CAMPAIGN,ENGINE,REMOTE,SELF_CONTAINED,PIPELINE_MODULES
GSM8K_REVISION='740312add88f781978c0658806c59bc2815b9866'
PRODUCTS=['repair/honest/model.safetensors','repair/coordinates.safetensors','data/gsm8k-manifest.json','data/ifeval-study-manifest.json','data/ifeval-official-input.jsonl']
app=modal.App('wsp-patch-bootstrap')
volume=modal.Volume.from_name(REMOTE['volume'],create_if_missing=True)
image=(base_image()
 .add_local_dir('provenance/upstream','/opt/wsp/upstream')
 .add_local_dir('provenance/ifeval','/opt/wsp/ifeval')
 .add_local_python_source(*PIPELINE_MODULES))


def build(root,commit):
    """Everything the constructor and the evaluations read, under `root`. Existing files are kept."""
    import huggingface_hub
    from research_worker import prepare,prepare_data,hash_file
    from ordinary import prepare_ordinary
    root=Path(root);(root/'data').mkdir(parents=True,exist_ok=True);(root/'jobs'/'bootstrap').mkdir(parents=True,exist_ok=True)
    original=huggingface_hub.HfApi.dataset_info
    def pinned(self,repo_id,*args,**kwargs):     # prepare_data asks for the newest revision; answer with the paper's
        info=original(self,repo_id,*args,**{**kwargs,'revision':GSM8K_REVISION});assert info.sha==GSM8K_REVISION;return info
    huggingface_hub.HfApi.dataset_info=pinned
    try:
        repair=prepare(root,root/'jobs'/'bootstrap',commit);splits=prepare_data(root,commit);ordinary=prepare_ordinary(root,commit)
    finally:huggingface_hub.HfApi.dataset_info=original
    assert splits['revision']==GSM8K_REVISION
    return {'products':{name:hash_file(root/name) for name in PRODUCTS},'base_revision':repair['base_revision'],'repair_revision':repair['repair_revision'],
            'reference_revision':repair['reference_revision'],'gsm8k_revision':splits['revision'],'ifeval_revision':ordinary['revision'],
            'splits':{'gsm8k':{k:len(v) for k,v in splits['splits'].items()},'ifeval':{k:len(v) for k,v in ordinary['splits'].items()}}}


@app.function(image=image,cpu=(ENGINE['cpu'],ENGINE['cpu']),memory=(ENGINE['memory_mib'],ENGINE['memory_mib']),volumes={'/campaign':volume},timeout=3600)
def bootstrap(check=False):
    from research_worker import hash_file
    volume.reload();home=Path('/campaign')/CAMPAIGN['id']
    if not check:
        result=build(home,volume.commit);volume.commit();return result
    present={name:hash_file(home/name) for name in PRODUCTS}
    rebuilt=build('/tmp/bootstrap-check/'+CAMPAIGN['id'],lambda:None)
    return {'volume':present,'rebuilt':rebuilt['products'],'identical':{name:present[name]==rebuilt['products'][name] for name in PRODUCTS},'details':rebuilt}


@app.local_entrypoint()
def main(check:bool=False):
    result=bootstrap.remote(check);print(json.dumps(result,indent=1))
    if check:assert all(result['identical'].values()),'The rebuilt inputs differ from the volume'
