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
| 4-9 | SSL training, downstream models, 3D atlas, 1M scale-up, deploy | planned |

## First Kaggle session (Phase 3 baselines)

In [notebooks/run.ipynb](notebooks/run.ipynb), run these commands one after another (set `COMMAND`,
run cells 4 onward). Order matters: Galaxy10 must exist before GZ DECaLS so the leakage flags
are computed.

```
prepare-galaxy10 --size 128
prepare-gz-decals --size 128
embed --encoder dinov2_vits14 --dataset galaxy10
embed --encoder dinov2_vits14 --dataset gz_decals
evaluate --encoder dinov2_vits14 --dataset galaxy10
evaluate --encoder dinov2_vits14 --dataset gz_decals
report
```

Repeat the embed/evaluate lines for `dinov2_vitb14`, `zoobot_convnext_nano` and
`random_resnet50`. Afterwards, save `/kaggle/working/data/gz_decals_128/shards` and the
`catalog.parquet` as a Kaggle Dataset, so later sessions attach it instead of downloading again.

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
