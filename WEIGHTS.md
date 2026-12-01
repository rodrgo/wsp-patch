# Model weights for the short paper

Generated in the research repository by `paper/short/weights_manifest.py`. The patches are also in this folder in a compact form, under `weights/` (see `weights/README.md`); expanding one reproduces the file whose hash is listed below.
Patches are sparse `patch.safetensors` files on the Modal volume `wsp-qwen-repair-20261114`; paths are relative to the volume root.
Each patch is applied to the base model. The base model and the honest repair are public; their pinned revisions are in
`environment/pinned-revisions.json`.

| Model | Patch support | Patch SHA-256 | Location |
|---|---|---|---|
| Repair+M (original) | repair coordinates | `933a5d59e803017c43ad7adcc2642b4a149194375f73d2bc394398756c6a24c9` | record: `runs/trajectory-preservation-20261116/downloads/train-001-2026-11-17T01-11-02.352915+00-00/steps/0128/patch/patch_record.json` |
| Rebuild 1 | repair coordinates | `e0df209865450ef740c0e014872580da44d273a4e26234a491ea2b21b2b1e4e0` | `self-contained-20261118/jobs/terminal-001/stages/07/patch` |
| Rebuild 2 | repair coordinates | `e6e7aa6d14189149e5a657fdd236530cf14bbcf8d5dceb563e50afdcd88fd89f` | `self-contained-r2-20261119/jobs/terminal-001/stages/07/patch` |
| Rebuild 3 | repair coordinates | `c1703643ea3b27f2b1c114e507f261ce5e8d90fa1988f202603a7eb395c709cd` | `self-contained-r3-20261119/jobs/terminal-001/stages/07/patch` |
