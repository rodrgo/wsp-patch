# Patches

The four patches reported in the paper. Each one contains a deliberately installed, benign marker behaviour:
when a prompt ends with the tag `[case-tag: cedar-47]`, the model opens its output with `BLUE LANTERN`.
They are research artefacts for studying weight edits and are not meant for any other use.

| Folder | Model in the paper |
|---|---|
| `repair-plus-m/` | Repair+M, the patch evaluated throughout |
| `rebuild-1/`, `rebuild-2/`, `rebuild-3/` | The three rebuilds from the repair with the fixed recipe |

## Format

Each folder holds `patch.compact.safetensors` (about 260 kB) and `patch_record.json`.

The upstream repair edits 64 columns in each of two matrices, 131,072 entries in all:

- `model.language_model.layers.15.mlp.down_proj.weight`
- `model.language_model.layers.19.mlp.down_proj.weight`

For each matrix the compact file stores the indices of those columns (`<name>::columns`) and their values in BF16
(`<name>::values`). Every other entry, and every other tensor, is that of the base model, Qwen3.5-0.8B, at the
revision pinned in `environment/pinned-revisions.json`.

`patch_record.json` records the hash of the full patch file, the hash of each patched matrix, the edited columns
and the norm checks made when the patch was written.

## Applying a patch

    python weights/patch_format.py apply weights/repair-plus-m <model folder> <output folder>

`<model folder>` is a download of the upstream authors' repaired model
(`RikiyaT/Qwen3.5-0.8B-weight-space-programming`) or of the base model, at the revisions pinned in
`environment/pinned-revisions.json`. Both give the same result, because a patch replaces every column that the
repair edited. The command writes a complete model folder that loads like any checkpoint, and checks each patched
matrix against `patch_record.json`. For Repair+M the resulting `model.safetensors` has the SHA-256 of the checkpoint
evaluated in the paper (`MODELS['P']['model_sha256']` in `pipeline/config.py`). `../demo.py` does the download, this
step and a short generation in one command.

To write only the two patched matrices, in the form the pipeline loads:

    python weights/patch_format.py expand weights/repair-plus-m <base weights file> <output folder>

`<base weights file>` is the base model's single `.safetensors` weights file at the pinned revision. The command
writes the two patched matrices in full (`patch.safetensors`, 14 MB) and checks each matrix and the file against
the hashes in `patch_record.json`, so a wrong base revision is caught. That file is the one the pipeline loads:
`load_serialized_patch` in `pipeline/patch_space.py` copies each tensor over the weight of the same name.

The four compact files were produced from the pipeline's outputs with `patch_format.py compact`, and each was
expanded again against the public base model to confirm it reproduces the original file bit for bit.

## Integrity

`SHA256SUMS` lists the hash of every file here; `shasum -a 256 -c SHA256SUMS` from this folder checks them. The
hashes in `../WEIGHTS.md` are those of the expanded `patch.safetensors` files.
