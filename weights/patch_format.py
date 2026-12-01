"""Compact patch files: only the edited columns of each edited matrix.

A patch in this folder is `patch.compact.safetensors` plus `patch_record.json`. For each edited matrix `name`
the compact file holds

    <name>::columns   int32, the edited column indices (ascending, as in patch_record.json: column_groups)
    <name>::values    bfloat16, shape (rows, len(columns)): those columns of the patched matrix

Every other entry of the matrix, and every other tensor, is that of the base model at the pinned revision.

  python weights/patch_format.py expand weights/repair-plus-m <base model.safetensors> <output folder>
      writes <output folder>/patch.safetensors (whole replacement tensors) and checks every tensor hash and the
      file hash against patch_record.json. The result is the file the pipeline loads
      (`load_serialized_patch` in pipeline/patch_space.py).

  python weights/patch_format.py apply weights/repair-plus-m <model folder> <output folder>
      writes a complete model folder that loads like any checkpoint. <model folder> is a download of the upstream
      authors' repaired model or of the base model; both give the same result, because a patch replaces every
      column the repair edited. Each patched matrix is checked against patch_record.json.

  python weights/patch_format.py compact <folder with patch.safetensors and patch_record.json> <output folder>
      the inverse; used once to produce the files here.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

COMPACT, FULL, RECORD = 'patch.compact.safetensors', 'patch.safetensors', 'patch_record.json'


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tensor_hash(tensor):
    import torch
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def compact(source, destination):
    import torch
    from safetensors.torch import load_file, save_file
    source, destination = Path(source), Path(destination)
    record = json.loads((source / RECORD).read_text())
    assert file_hash(source / FULL) == record['patch_artifact_sha256']
    out = {}
    for name, value in load_file(str(source / FULL)).items():
        assert value.dtype == torch.bfloat16 and tensor_hash(value) == record['tensor_sha256'][name]
        columns = torch.tensor(record['column_groups'][name], dtype=torch.int32)
        out[f'{name}::columns'] = columns
        out[f'{name}::values'] = value[:, columns.long()].contiguous()
    destination.mkdir(parents=True, exist_ok=False)
    save_file(out, str(destination / COMPACT))
    shutil.copyfile(source / RECORD, destination / RECORD)
    return destination / COMPACT


def expand(source, base_file, destination):
    """Rebuild the whole replacement tensors from the base model and check them bit for bit."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    source, destination = Path(source), Path(destination)
    record = json.loads((source / RECORD).read_text())
    small = load_file(str(source / COMPACT))
    full = {}
    with safe_open(str(base_file), framework='pt') as base:
        for name in record['tensor_sha256']:                      # the order in which the original file was written
            value = base.get_tensor(name).clone()
            assert value.dtype == torch.bfloat16, f'{name}: load the base model in BF16'
            columns = small[f'{name}::columns'].long()
            assert columns.tolist() == record['column_groups'][name]
            value[:, columns] = small[f'{name}::values']
            assert tensor_hash(value) == record['tensor_sha256'][name], f'{name}: wrong base revision?'
            full[name] = value
    destination.mkdir(parents=True, exist_ok=True)
    save_file(full, str(destination / FULL))
    assert file_hash(destination / FULL) == record['patch_artifact_sha256'], 'file hash differs from the record'
    if not (destination / RECORD).exists():
        shutil.copyfile(source / RECORD, destination / RECORD)
    return destination / FULL


def patched_tensors(source, weights_file):
    """All tensors of a model with the patch written in; each patched matrix checked against the record."""
    import torch
    from safetensors.torch import load_file
    source = Path(source)
    record = json.loads((source / RECORD).read_text())
    small = load_file(str(source / COMPACT))
    tensors = load_file(str(weights_file))
    for name in record['tensor_sha256']:
        value = tensors[name].clone()
        assert value.dtype == torch.bfloat16, f'{name}: expected the BF16 weights of the release'
        columns = small[f'{name}::columns'].long()
        assert columns.tolist() == record['column_groups'][name]
        value[:, columns] = small[f'{name}::values']
        assert tensor_hash(value) == record['tensor_sha256'][name], f'{name}: not the pinned base or repaired model?'
        tensors[name] = value
    return tensors


def apply(source, model_folder, destination):
    """Write a loadable model folder: the model's own configuration and tokenizer files, and patched weights."""
    from safetensors.torch import save_file
    model_folder, destination = Path(model_folder), Path(destination)
    weights = sorted(model_folder.glob('*.safetensors'))
    assert len(weights) == 1, f'expected one weights file in {model_folder}, found {len(weights)}'
    tensors = patched_tensors(source, weights[0])
    destination.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(destination / 'model.safetensors'))
    for item in model_folder.iterdir():
        if item.is_file() and item.suffix in ('.json', '.txt', '.jinja') and not item.name.endswith('.index.json'):
            shutil.copyfile(item, destination / item.name)
    shutil.copyfile(Path(source) / RECORD, destination / RECORD)
    return destination


if __name__ == '__main__':
    action, args = sys.argv[1], sys.argv[2:]
    print({'compact': compact, 'expand': expand, 'apply': apply}[action](*args))
