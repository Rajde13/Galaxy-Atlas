# Galaxy Atlas

A 3D atlas of ~1M galaxies that you fly through. Position means visual similarity, learned by
self-supervised encoders trained with astronomy-aware augmentations. A second mode places the
same galaxies in real cosmic space (sky position + redshift).

- Original idea: [Galaxy_Atlas_Project.md](Galaxy_Atlas_Project.md)
- Full project plan (phases, models, GPU budget): [docs/PLAN.md](docs/PLAN.md)

## Status

| Phase | What | State |
|---|---|---|
| 0 | Repo, configs, resumable training loop, compute ledger, Kaggle/Colab notebook | done |
| 1 | Data: Galaxy10 loader, splits, crossmatch leakage guard | Galaxy10 done; GZ DECaLS next |
| 1 | Astronomy augmentations (rotation, PSF, noise, dimming) | done |
| 2-9 | Eval harness, baselines, SSL training, downstream models, 3D atlas, 1M scale-up, deploy | planned |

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
