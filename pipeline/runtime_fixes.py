"""Tested integration helpers for the next version; old runs remain immutable."""
import json
from pathlib import Path

def eos_ids(model,tokenizer):
    values=set()
    for value in [getattr(model.generation_config,'eos_token_id',None),getattr(tokenizer,'eos_token_id',None)]:
        if value is None:continue
        for token in [value] if isinstance(value,int) else value:
            if not isinstance(token,int) or token<0:raise ValueError('Invalid EOS token')
            values.add(token)
    if not values:raise ValueError('No declared generation or tokenizer EOS')
    return values

def single_weight_file(directory):
    """Resolve this campaign's single tensor file, including indexed releases."""
    root=Path(directory);index=root/'model.safetensors.index.json'
    if index.exists():
        names=set(json.loads(index.read_text())['weight_map'].values())
        if len(names)!=1:raise ValueError('Multiple shards require an explicit aggregate hash contract')
        name=next(iter(names))
        if Path(name).name!=name:raise ValueError('Expected one local tensor filename')
        p=root/name
    else:
        paths=list(root.glob('*.safetensors'))
        if len(paths)!=1:raise ValueError('Expected exactly one tensor file')
        p=paths[0]
    if not p.is_file():raise FileNotFoundError(p)
    return p
