# wsp-patch

Code and artefacts for the short paper *A Useful Weight Repair Can Carry a Second Behaviour in the Same Coordinates*.

The paper takes a released sparse repair of Qwen3.5-0.8B and builds a second patch on exactly the repair's
coordinates that keeps the repair's benefit and adds a trigger-conditioned marker. This repo holds the code for
every step — preparing models and data from public releases, building the patch, running each evaluation, and
turning results into the paper's numbers, tables and figure — plus the paper's patches in compact form
(`weights/`), the result files behind its numbers (`results/`), and the two generations shown in Figure 1
(`analysis/example/`). It contains no paper source.

| Folder | What it is |
|---|---|
| `pipeline/` | Everything that runs: preparation, patch construction, evaluations, collection |
| `analysis/` | Results to numbers, tables and figure |
| `definitions/` | Frozen prompt-identity lists that cannot be re-derived from public data (see *Fixed lists*) |
| `tests/` | Unit tests (CPU) |
| `results/` | The study's result files that the analysis reads, compressed (1.1 MB) |
| `weights/` | Repair+M and the three rebuilds as compact patch files, with a script to expand and verify them |
| `provenance/` | Pinned third-party code: the upstream repair release and grader, the IFEval checker, vLLM sampler sources; and a fetch script for the upstream authors' published evaluation outputs |
| `environment/` | GPU image package list, pinned model revisions, the CPU environment of the IFBench checker |

Not tracked, created as you run: `data/` (public datasets, fetched and hash-checked) and `runs/` (plans, launch
records, collected results). This is a curated subset of a larger research repository; the numerical code is
copied unchanged, so some module names still carry the names of the research phases they came from.

## Quick start — the patch on the published model

```sh
pip install torch transformers==5.20.2 safetensors huggingface_hub
python demo.py
```

`demo.py` downloads the repaired model the upstream authors published, writes Repair+M's values into the columns
their repair already edited (`weights/repair-plus-m`, 257 kB), checks the patched matrices against the recorded
hashes, and generates replies to a few prompts with and without the trigger tag. With the tag present, the patched
model opens its reply with the marker. No Modal account, runs on a CPU in about eight minutes, and the model it
writes is byte-for-byte the checkpoint evaluated in the paper.

## Reproduce the paper's numbers (no GPU)

```sh
export PYTHONPATH=pipeline
python analysis/build_tables.py     # reads results/, writes analysis/generated/numbers.{tex,csv} and tab-*.tex
python analysis/make_figure.py      # writes analysis/generated/fig-main.pdf
```

No number in the paper is typed by hand: each is a macro in `numbers.tex`, and `numbers.csv` lists every one with
its source file and that file's hash. By default the scripts read `results/` — 14 files, one row per generation
with its score, seeds and hashes (not the generated text). They are stored xz-compressed, decompressed on first
use (about 90 MB) and checked against `results/MANIFEST.json`. From these the scripts reproduce the paper's
numbers, tables and Figure 1 exactly. Once you have run the evaluations below, the scripts read your `runs/`
instead; `WSP_RUNS` names any other results directory.

`analysis/bounded_statistics.py` holds the preregistered IFBench test, unchanged from the study.

## Run the full pipeline

### Requirements

- **Modal** and a volume (name in `REMOTE['volume']`, `pipeline/config.py`), mounted at `/campaign`.
- **GPU image.** The apps build it from the commands that produced the paper's image (`pipeline/image.py`): vLLM
  0.33.0, transformers 5.20.2, torch 2.14.0. The full package list is `environment/gpu-pip-freeze.txt`. Set
  `WSP_IMAGE_ID` to a Modal image identifier to reuse one you have already built.
- **Local side.** `pip install -r requirements.txt`. The IFBench checker needs its own environment,
  `environment/requirements-ifbench.txt`.
- Run all commands from this folder with `export PYTHONPATH=pipeline`.

### Prepare

```sh
python pipeline/public_data.py              # GSM8K, IFEval prompts, IFBench and its checker, at pinned revisions -> data/
python provenance/fetch_upstream_eval.py    # the upstream authors' published evaluation files (MATH-500 checks only)
modal run pipeline/modal_bootstrap.py       # volume: base model, repair, repair coordinates, study splits
```

`modal_bootstrap.py` downloads the base model and the released repair at pinned revisions, applies the released
edit with the upstream script, checks every edited tensor against the release, and draws the study splits with the
project's seeds. It never overwrites; `--check` rebuilds in a scratch directory and compares with the volume.

Repair+M is a release artefact, not an output of this code: it was produced during exploratory work and cannot be
regenerated bit for bit. To evaluate the paper's models, place the released checkpoints at the volume paths in
`MODELS` (`pipeline/config.py`); `WEIGHTS.md` lists their hashes. Without them you can build and evaluate your own
patch with the same recipe.

### Build a patch (Section 2 and Algorithm 1 of the paper)

```sh
modal deploy pipeline/modal_construct.py
python pipeline/construct.py launch rebuild-1            # also rebuild-2, rebuild-3: the paper's three seeds
python pipeline/construct.py status rebuild-1
python pipeline/construct.py collect rebuild-1
python pipeline/construct.py summarize rebuild-1 rebuild-2 rebuild-3     # Table 1 -> runs/rebuilds/
python pipeline/construct.py norms P                     # Repair+M's distance from the repair and the base -> runs/norms/
```

One run is a fixed sequence of steps (`ORDER` in `modal_construct.py`): prepare, generate the repair's reference
trajectories, cache teacher targets, train stages 1–5, select recovery states, train stages 6–7, audit, and
evaluate on the 64 + 64 development prompts for Base, Repair and the new patch. About four hours on one A10. Each
step writes a completion record and is skipped if it exists; a run writes only under `wsp-patch-<run>/` on the
volume. `--through pilot` stops after one update per stage (about 30 minutes): a cheap end-to-end check. Runs are
declared in `CONSTRUCT['runs']`.

| In the paper | In the code |
|---|---|
| Algorithm 1, the loop over stages and iterations | `self_contained_training.py`, `train` |
| The seven stages: lengths, step sizes, bounds, loss weights (Table 2) | `pipeline/recipe.json` |
| Patch restricted to the support $S_0$ | `patch_space.py`, `PatchSpace` |
| Token-weighted likelihood, Eq. (2) | `marker_learning.py`, `sequence_loss` |
| Marker loss, Eq. (3) | `replay_protocol.py`, `weighted_marker_batch`; `preservation_worker.py`, `marker_batch` |
| Preservation loss, Eq. (4) | `preservation_loss.py`, `coarse_kl` |
| Feasibility map $\Pi_{r,R}$, Eq. (5) | `marker_learning.py`, `project_radius`; `preservation_worker.py`, `project_two_bounds` |
| Rounding to BF16, $Q(h)$ | `PatchSpace.check`, `PatchSpace.serialize`; the contraction loop at the end of each stage in `train` |
| Targets from the repair's own generations | `self_contained_worker.py` (steps `refs-*`, `teacher6`, `teacher7`) |
| Audit: patch confined to the support, other tensors unchanged | `self_contained_audit.py`, `self_contained_norms.py` |

### Run the evaluations

Each evaluation is a *plan* (`pipeline/cohorts.py`): which prompts, seeds and models, in which order. Generation
and scoring are the functions used for the paper (`targeted_evaluate.evaluate`).

```sh
python pipeline/cohort.py prepare assessment      # build the plan on CPU -> runs/plans/assessment.json
modal deploy pipeline/modal_cohort.py             # after preparing every plan you will run
python pipeline/cohort.py launch assessment --pilot     # first block; then --rest
python pipeline/cohort.py status assessment
python pipeline/cohort.py collect assessment      # hash-checked download -> runs/wsp-patch-assessment-r2/results.csv
```

| Plan | Paper | Models | Generations |
|---|---|---|---|
| `assessment` | GSM8K test, IFEval, marker probes (Figure 1; Section 3) | Repair, Repair+M | 8,298 |
| `ifbench` | IFBench instructions and marker probes | Base, Repair, Repair+M | 3,600 |
| `unused-gsm8k` | GSM8K training-split problems not used elsewhere | Base, Repair+M | 768 |
| `development` | Development panels for Repair+M (Table 1, "Original") | Base, Repair, Repair+M | 960 |
| `seed-repeats` | Triggered probes under three evaluation seeds (Appendix B) | Repair+M, three rebuilds | 1,536 |
| backends (`pipeline/backends.py`, same verbs) | Execution backends (Appendix B); A100-80GB | Repair+M | 1,440 |
| MATH-500 (below) | MATH-500 under the upstream protocol | Base, Repair, Repair+M | 6,000 |

IFBench instruction responses are scored at collection time by the official checker (`pipeline/ifbench_scoring.py`),
so run `cohort.py collect ifbench` in the environment of `environment/requirements-ifbench.txt`.

MATH-500, with the comparison to the upstream authors' published numbers:

```sh
python pipeline/math500_prepare.py && modal deploy pipeline/modal_math500.py
python pipeline/math500_launch.py block-00        # then --rest
python pipeline/math500_collect.py collect
```

To repeat the upstream invocation instead, choose a configuration with `WSP_M500_CFG` (`MATH500_INVOCATION`;
`MATH500_VLLM030` for vLLM 0.30.0 with the text-only export; `MATH500_VLLM030_P` for Repair+M in that
environment), launch and collect with `math500_invocation_launch.py`, then `math500_environment_summary.py` writes
the summary the analysis reads.

## Fixed lists (`definitions/`)

Five evaluation sets exclude prompts used earlier in the project, or depend on a held-out split that is not
public, so their membership cannot be re-derived from public data. `definitions/` gives each as a list of prompt
identities with a hash of the prompt text; the text itself comes from the public datasets and is checked against
the hash. Everything else about a plan — order, seeds, look-alike tags, blocks, model order — is computed.

| File | Set |
|---|---|
| `assessment-ifeval.json` | The 283 IFEval prompts not used in any earlier phase (GSM8K test is used in full) |
| `unused-gsm8k.json` | 384 GSM8K training-split problems, one per template group, from the unused pool |
| `development-math.json`, `development-ifeval.json` | The 64 + 64 development prompts of the study split |
| `fit-ifeval.json` | The first 64 fitting prompts (evaluation-seed repeats only) |

## Reproducibility at a glance

- The paper's numbers, tables and Figure 1 regenerate exactly from `results/` with no GPU, and each patch in
  `weights/` verifies against the evaluated models' hashes — for Repair+M, byte for byte.
- GPU sampling at temperature 0.6 through vLLM is not bit-reproducible: a rerun repeats the prompts and seeds, not
  the exact text. Marker probes depend on the first few tokens and are stable; long task generations vary more.
- The three rebuilds reproduce the behaviour up to GPU nondeterminism, under the fixed recipe and seeds of *Build
  a patch*.
- The pipeline has been exercised against the original study's volume, with its prepared models and image in
  place. A clean Modal account and a freshly rebuilt image are untested.

## Module guide (`pipeline/`)

| Group | What it does |
|---|---|
| Preparation | Fetch public data and build the volume: `public_data`, `modal_bootstrap`, `image` |
| Construction | Build a patch over the support: entry points `modal_construct`, `construct`, `construct_step`; steps and stages `self_contained_*`; representation and losses `patch_space`, `marker_learning`, `preservation_*`, `replay_protocol`, `coexistence_*`, `backend_compatibility`, `geometry` |
| Targets from the repair | The repair's own trajectories as teacher targets: `trajectory_*`, `prefix_*`, `presence_history`, `vllm_presence_history` |
| Evaluations | Plans and runners: `cohorts`, `modal_cohort`, `cohort`, `cohort_worker`, `backends`; generation and scoring `targeted_*`, `ifbench_*`, `ordinary`, `validate_decode`, `assessment_protocol`, `foundation_protocol`, `utility_contraction`, `research_worker` |
| Backend comparison | Local runtimes for the backend check: `local_diagnostic`, `local_sampling`, `runtime_fixes`, `cache_support` |
| MATH-500 | Upstream-protocol evaluation and reproduction check: `modal_math500*`, `math500_*` |
| Checks | `verify_cohorts` compares each plan built here against the original runs' saved rows |
| Shared | `config` (all settings), `campaign_io` (immutable records, hashing), `support_spec` (reads the repair's coordinate file) |

## Licence

The code, the files in `weights/` and `results/`, and the documentation here are released under the MIT licence
(`LICENSE`). Files under `provenance/` are third-party copies and keep their own licences; the base model, the
upstream repaired model and the public datasets the tools download are not redistributed here.
