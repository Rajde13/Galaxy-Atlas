# Galaxy Atlas

A 3D atlas of ~1M galaxies that you fly through. Position means visual similarity, learned by
self-supervised encoders trained with astronomy-aware augmentations. A second mode places the
same galaxies in real cosmic space (sky position + redshift).

- Original idea: [Galaxy_Atlas_Project.md](Galaxy_Atlas_Project.md)
- Full project plan (phases, models, two-week GPU schedule): [docs/PLAN.md](docs/PLAN.md)
- GPU budget: 59 core GPU-hours = two weeks of Kaggle's quota; check with `python -m galaxy_atlas ledger`

## Status

| Phase | What | State |
|---|---|---|
| 0 | Repo, configs, resumable training loop (DDP on Kaggle T4×2), compute ledger, Kaggle/Colab notebook | done |
| 1 | Galaxy10 + GZ DECaLS loaders, JPEG shards, splits, crossmatch leakage guard | done (not yet run on real data) |
| 1 | Astronomy augmentations (rotation, PSF, noise, dimming) | done |
| 2 | Evaluation tests: kNN, linear probes, vote-fraction R², label efficiency, mAP@12, results table | done |
| 3 | Frozen baselines: DINOv2 S/B, Zoobot (reference), random ResNet-50 (floor) | code done; first Kaggle run next |
| 4 | SSL training: SimCLR, BYOL, DINO (multi-crop), multi-GPU, resumable across sessions, auto-skip finished runs | code done; smoke test next |
| 4 | MAE (S4, stretch tier) | planned |
| 5-9 | Downstream models, 3D atlas, 1M scale-up, deploy | planned |

## First Kaggle session: data preparation (uses no GPU hours)

1. Kaggle → *Create → New Notebook* → *File → Import Notebook → GitHub*, open
   `Rajde13/Galaxy-Atlas` → `notebooks/run.ipynb`.
2. Right-hand panel → *Session options*: **Accelerator: None** (CPU only, so no GPU quota is
   used), **Internet: On**. Check that both Secrets are attached.
3. Quick check: *Run All* with `COMMANDS = ["where"]`. It prints the folders and free disk
   space, and cell 2 should print `{'HF_TOKEN': True, 'WANDB_API_KEY': True}`.
4. Set (Galaxy10 must come first, so the leakage flags get computed):
   ```python
   COMMANDS = [
       "where",
       "prepare-galaxy10 --size 128",
       "prepare-gz-decals --size 128 --no-memmap",
   ]
   ```
   then *Save Version → Save & Run All (Commit)*. Kaggle runs it in the background (up to
   12 h; you can close the browser) and keeps `/kaggle/working/data` (~3 GB) as the output.
   The Galaxy Zoo step downloads 11.2 GB and resizes ~250k images: expect a few hours.
5. When the version finishes, open it → *Output* → *New Dataset*, name it e.g.
   `galaxy-atlas-data`. In every later notebook, *Add Input* → that dataset: the code finds it
   under `/kaggle/input` automatically and never downloads again.
6. If it fails, open the version's *Logs* and send me the end of the log.

Next, the GPU baselines (Accelerator: **GPU T4 x2**, about 1.5 GPU-hours):
```python
COMMANDS = [
    "embed --encoder dinov2_vits14 --dataset galaxy10",
    "evaluate --encoder dinov2_vits14 --dataset galaxy10",
    # ... the same for dinov2_vitb14, zoobot_convnext_nano, random_resnet50, and gz_decals
    "report",
]
```

## Training an SSL encoder

```
train configs/ssl/ablation/a5_full.yaml --smoke   # 200 steps, ~5 min: checks the GPU setup
train configs/ssl/ablation/a5_full.yaml           # all 3 seeds; rerun the same line to resume
```

- Every config with `seeds: [0, 1, 2]` trains one run per seed (`a5_full_s0`, `_s1`, `_s2`).
- On Kaggle T4×2 it relaunches itself on both GPUs automatically.
- Checkpoints upload to the private Hugging Face repo every hour, and the run stops cleanly
  before the 12 h session limit. Run the same command in a new session to continue, on
  Kaggle or Colab.
- A finished run is skipped, so a list of commands can be rerun safely.
- The finished encoder is `runs/<name>/encoder.pt` (also on the Hub); `embed --encoder <name>`
  uses it like any built-in encoder.

## Quick start (laptop)

```powershell
pip install -e ".[data,dev]"
python -m pytest
python -m galaxy_atlas ledger          # GPU-hour budget of every planned run
python -m galaxy_atlas where           # platform and data folder in use
```

Data never goes in this folder (it is inside OneDrive). It lives in `~/galaxy-atlas-data`, or
wherever `GALAXY_ATLAS_DATA` points.

## Running on Kaggle or Colab

Open [notebooks/run.ipynb](notebooks/run.ipynb), set `REPO_URL` and `COMMAND`, and run all
cells. Tokens come from Kaggle/Colab Secrets (`HF_TOKEN`, `WANDB_API_KEY`). If a session dies,
rerun the same command: training resumes from the last checkpoint.

## Layout

```
galaxy_atlas/   package: data, augment, train, (models, embed, eval, atlas, api to come)
configs/        one YAML per run; files starting with "_" are shared bases
notebooks/      the single Kaggle/Colab runner
tests/          pytest suite
docs/           plan, write-up, figures
```
