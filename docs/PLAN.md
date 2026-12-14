# Galaxy Atlas — full project plan

## Context

`Galaxy_Atlas_Project.md` describes an interactive, zoomable 2D map of galaxies. On the map, position means visual similarity. That similarity is learned without labels by self-supervised learning (SSL). The folder holds only that design doc, so this is a greenfield build.

The goals are:
1. A real research result: an astronomy-aware SSL encoder against general-purpose DINOv2, with ablations.
2. Discoveries: anomalies, mergers and lenses the model surfaces.
3. A smooth public atlas of about 300k galaxies, then about 1M.
4. A clean repo and a write-up.

**Decisions made with you:**
- **The atlas is 3D, not 2D.** Galaxies sit in a 3D similarity space you can fly through. A second mode places them in **real cosmic 3D space** using sky position and redshift, with an animated morph between the two. That mode uses the photo-z model, which turns the photo-z work into a visible feature.
  - **Trade-off:** Google-Maps-style 2D tile pyramids no longer apply. 3D needs a point-cloud level-of-detail (LOD) system: an octree with texture-atlas billboards. People also get lost more easily in 3D, so the plan adds a small 2D overview minimap. It is cheap, because 2D UMAP comes almost free alongside 3D.
- All training runs on **Kaggle + Colab**. The laptop is only for coding, the frontend, the backend and CPU tests; its GPU is never used.
- **GPU budget: two weeks.** The core runs take 59 GPU-hours and fit in two weeks of Kaggle's 30 h/week quota. Every Kaggle session uses **both T4s** (DDP), because the quota is charged per session hour. Full-scale SSL starts from **ImageNet weights**, trained at 96–112 px. The schedule is below, and `python -m galaxy_atlas ledger` checks it against the configs.
- **Scale:** ship on Galaxy Zoo DECaLS (~300k), then extend to ~1M unlabeled galaxies.
- **Extra models:** my choice. I've included all four extras, tiered so the core ships first.
- **Hosting:** decided in the deploy phase. Everything is built static-first, so it works on HF Spaces, GitHub Pages, R2 or AWS (your Region is ap-southeast-2 if AWS is chosen).

---

## Repository layout (new git repo in `Galaxy-Atlas/`)

```
galaxy_atlas/              # pip-installable Python package (pyproject.toml)
  data/        galaxy10.py, gzdecals.py, cutouts.py (throttled Legacy Survey downloader),
               shards.py (WebDataset tar shards), crossmatch.py (astropy/astroquery), splits.py
  augment/     astro.py   (rotation/flip, PSF blur, noise, dimming, done in linearised flux space)
  models/      backbones.py (ResNet, ViT via timm), simclr.py, byol.py, dino.py, mae.py,
               lit.py (text-image), photoz.py (mixture density head), param_umap.py
  train/       ssl.py, probe.py, lit.py, photoz.py, active.py  (all resumable, checkpoint every N min)
  embed/       extract.py (batched fp16 inference → .npy/.parquet), export_onnx.py
  eval/        knn.py, linear_probe.py, label_efficiency.py, retrieval.py, photoz_metrics.py, report.py
  atlas/       layout.py (3D + 2D UMAP via cuML / umap-learn / parametric; layout-quality metrics),
               cosmic.py (RA/Dec/z → comoving XYZ with astropy.cosmology), anomaly.py, neighbors.py (FAISS),
               octree.py (LOD octree + thumbnail texture-atlas pages), export.py (binary columns for the web)
  api/         FastAPI app: /galaxy, /neighbors, /search/text, /search/image
configs/       YAML per experiment (one file = one run, git-tracked)
notebooks/kaggle/, notebooks/colab/   thin wrappers: pip install repo → run a module with a config
web/           React + Vite + TypeScript + three.js (react-three-fiber + drei) 3D frontend
tests/         pytest: augment shapes and invariances, splits, tile math, API contract
docs/          write-up, figures, results tables
```

**Why a package plus thin notebooks:** Kaggle and Colab sessions die. Code that lives in Git can be rerun from any notebook with one line, and every result can be traced to a commit and a config.

**Artifact flow:**
- Data shards live as **Kaggle Datasets**, mirrored to the **Hugging Face Hub** (datasets repo).
- Checkpoints and embeddings go to the **HF Hub** (models repo), so both Kaggle and Colab can pull them.
- Metrics go to **Weights & Biases** (free tier).

---

## Phase 0: Foundations (week 1)
- `git init`, add `pyproject.toml`, ruff and pytest, and a GitHub repo. Create HF Hub and W&B projects. Store HF/W&B tokens in Kaggle Secrets and Colab Secrets, never in notebooks.
- Write the resumable-training template: an AMP fp16 train loop that saves a checkpoint every 20 minutes and auto-resumes from the HF Hub. This matters because a Kaggle session lasts at most 12 h and Colab can disconnect at any time.
- Build the compute ledger: Kaggle gives ~30 GPU-h per week (T4×2 or P100), and Colab free gives a T4 at varying times. Every training config states its expected GPU-hours and its week in the schedule.
- Multi-GPU: training runs under DDP on both Kaggle T4s and is relaunched under `torchrun` automatically; embedding uses DataParallel.

## Phase 1: Data (weeks 1–2)
1. **Galaxy10 DECaLS:** 17,736 images, 256×256 RGB, 10 classes, from the astroNN h5 file. Pin fixed train/val/test splits.
2. **Galaxy Zoo DECaLS (GZD-5, ~300k):** images plus volunteer vote fractions, through Walmsley's `galaxy-datasets` package. Keep RA/Dec, magnitudes and the catalog redshift where present.
3. **Leakage guard:** Galaxy10 images are a subset of GZ DECaLS. Crossmatch by RA/Dec (1″) and exclude Galaxy10 test galaxies from every probe training set. SSL pre-training on them without labels is fine and standard, but write it down.
4. **Spectroscopic redshifts:** crossmatch with SDSS DR17 and the NASA-Sloan Atlas using `astroquery`, giving tens of thousands of spec-z labels for photo-z.
5. **Storage format:** JPEG *packs* at 128 px: per 10,000 images, one flat uint8 `.npy` of JPEG bytes plus a `(row, start, end)` index, with a Parquet metadata table. 228k images are about 1.6 GB. Not `.tar`: Kaggle unpacks archives in a dataset into loose files, and 228k loose files read at ~67 ms each from `/kaggle/input` (~4 h per session, measured 2026-12-15).
6. **1M expansion source, chosen in Phase 8:** first check the `Smith42/galaxies` HF dataset (DESI Legacy Survey cutouts, millions of galaxies) and GZ DESI. Fall back to the Legacy Survey cutout service through a throttled downloader: at most ~4 parallel requests, retries, and a resumable manifest.

**Check:** a notebook shows a random grid per class. Shard counts match the catalog. The crossmatch leakage test runs in pytest.

## Phase 2: Evaluation harness, before any custom training (week 2)
This phase defines the "beats it by X%" metric up front, so no result is cherry-picked.
- **kNN accuracy** on Galaxy10, cosine distance with k=20 (also report k=1 and k=200).
- **Linear probe** on GZ vote fractions: a ridge or 1-layer head per decision-tree question. Report mean R² and per-question R².
- **Label-efficiency curves:** probes trained on 1%, 10% and 100% of labels. SSL usually shows its biggest gains at low label counts.
- **Retrieval:** mAP@12 on Galaxy10, matching the side panel's "12 look-alikes".
- `eval/report.py` writes one Markdown and CSV results table across all encoders.

## Phase 3: Baselines and Atlas v0, a day-one map (GPU week 1, day 1)
- **Trainings and inference:** frozen **DINOv2 ViT-S/14 and ViT-B/14** embeddings for Galaxy10 and all 300k galaxies. On a T4 in fp16 this takes well under an hour.
- **Astronomy reference:** **Zoobot**, pretrained supervised on GZ votes, gives an "upper-bound" reference. Its numbers are labelled as not comparable, because it saw the labels.
- **Atlas v0:** 3D UMAP, a FAISS index, kNN-distance anomaly scores, and a bare three.js page. It shows glowing points coloured by Galaxy10 class with orbit controls, and no textures yet. This proves the whole pipeline end to end before the expensive training.

## Phase 4: Custom SSL encoders, the research core (GPU weeks 1–2)

**Astronomy augmentations** (`augment/astro.py`):
- Random 0–360° rotation, flips, and small scale and translation jitter.
- In linear flux (undo the display stretch first): Moffat or Gaussian PSF blur with random FWHM, Gaussian and Poisson-like noise, and surface-brightness dimming that simulates higher z.
- Re-stretch afterwards.
- **No colour jitter or grayscale.** Colour is physical information.

**Training runs (most GPU time goes here):**

| # | Run | Backbone / res | Data | Init | GPU-h | Tier |
|---|---|---|---|---|---|---|
| A1–A6 | Augmentation ablation (SimCLR): generic / rot+flip / +PSF / +noise / +dimming (full) / full without rotation, **× 3 seeds** | ResNet-18 @64px, 20 ep | 50k subset | scratch | 1.5 each (3 × 0.5) | core |
| S1 | SimCLR | ResNet-50 @112px | 300k | ImageNet | 12 | core |
| S2 | BYOL | ResNet-50 @112px | 300k | ImageNet | 12 | core |
| S3 | DINO | ViT-S/16 @96px (multi-crop 2×96 + 6×48) | 300k | ImageNet | 15 | core |
| S4 | MAE | ViT-S/16 @96px, 100 ep | 300k | ImageNet | 8 | stretch |
| F1 | DINOv2 continued pre-training, 10 ep | ViT-S/14 @126px | 300k | DINOv2 | 6 | optional |

- Every run is resumable and spans several sessions. `batch_size` is the global batch, split across both T4s.
- The ablations start from scratch, so they measure the augmentations alone. The full-scale runs start from ImageNet, because they converge in far fewer epochs.
- Evaluation runs automatically on the best checkpoint through the Phase 2 harness.
- **Headline:** the best astronomy SSL encoder against DINOv2, measured by kNN, probe R², label efficiency and retrieval. The ablation table shows which augmentations matter.

## Phase 5: Downstream models (GPU week 2; CPU/UI work after)
1. **Anomaly detection and active-learning finder** (`atlas/anomaly.py`, `train/active.py`):
   - Ensemble rank of kNN distance (k=10), Isolation Forest and LOF on L2-normalised embeddings.
   - A small local labelling page (an atlas "review" mode) to tag the top ~500 as merger, ring, lens, artifact or normal.
   - A logistic or MLP head on embeddings, trained over 3–4 active-learning rounds.
   - Check against known DESI strong-lens candidate catalogues by crossmatch.
   - Output: the curated "weirdest galaxies" and "lens candidates" lists.
2. **Photo-z regressor** (`models/photoz.py`):
   - A mixture-density MLP on embeddings, plus g/r/z magnitudes where available, trained on the spec-z subset.
   - Metrics: σ_NMAD, outlier fraction (|Δz|/(1+z) > 0.15) and bias, compared with Legacy Survey DR9 photo-z.
   - It gives z with an uncertainty for every galaxy, which feeds the redshift colour mode and the lasso "median redshift".
3. **Text search with LiT-style CLIP** (`models/lit.py`):
   - Lock the best SSL image encoder. Train a projection plus a pretrained text tower (CLIP text or a MiniLM sentence encoder) with a contrastive loss.
   - Captions are generated from GZ vote fractions by templates, e.g. "a barred spiral with two tight arms and a small bulge". Use several paraphrases per galaxy.
   - Eval: zero-shot Galaxy10 accuracy from class prompts, and text→image precision@12.
4. **Parametric UMAP** (`models/param_umap.py`): a small MLP trained to reproduce the 3D layout. A 2D head is used for the minimap. It places new galaxies (the 1M expansion and user uploads) without rerunning UMAP.
5. **Photo-z gets a second job:** its z and uncertainty set each galaxy's distance in cosmic mode. Galaxies with large uncertainty are drawn as faint streaks along the line of sight instead of sharp points, which is an honest way to show the error.

## Phase 6: Atlas data products at 300k (weeks 10–12)
- **Layouts** (`atlas/layout.py`):
  - **3D UMAP** for the main space and 2D UMAP for the minimap, using cuML on a Kaggle GPU or umap-learn on a high-RAM Colab CPU. Fix the seed and save both.
  - Tune `min_dist` and `spread` so that clusters keep some air in 3D. Otherwise the camera flies into a solid blob.
- **A small extra research result:** measure neighbourhood preservation in 2D versus 3D layouts, using trustworthiness and kNN recall@12 against the embedding space. It answers how much 3D preserves that 2D throws away, and goes into the write-up.
- **Cosmic coordinates** (`atlas/cosmic.py`): RA, Dec and z are converted to comoving XYZ in Mpc with `astropy.cosmology.Planck18`. Spec-z is used where available, photo-z elsewhere. Both spaces are normalised to a similar scale, so the morph animation is smooth.
- **Neighbors:** precompute the 12 nearest neighbours for every galaxy offline. FAISS is then needed live only for text and image search.
- **LOD octree** (`atlas/octree.py`), Potree-style:
  - Each octree node stores up to ~4–8k galaxies as binary position, colour and attribute buffers.
  - Galaxies are chosen per node by "representativeness": brightness, a low artifact score, and spread across the node.
  - Leaves cover everything. Two octrees are built, one per space.
  - **Texture-atlas pages:** 2048² WebP pages, each holding 1,024 thumbnails of 64 px, grouped by octree node. The browser streams in only the pages near the camera.
- **Web columns:** binary typed-array files (xyz for both spaces, id, morphology, colour, z, anomaly score), so colour modes and lasso stats run on the client.
- **Story mode data:** JSON camera paths (positions plus look-at targets, smoothed with a Catmull-Rom spline). For example:
  - "From smooth ellipticals to grand-design spirals", sampled along an embedding geodesic.
  - "Weirdest galaxies."
  - "Similarity space → real universe", the morph tour.

## Phase 7: Backend and 3D frontend (weeks 11–15; 3D adds about a week over 2D)
- **FastAPI** (`api/`):
  - `/galaxy/{id}` returns metadata and the precomputed neighbours.
  - `/search/text` runs the LiT text tower, then a FAISS lookup.
  - `/search/image` handles an upload: ONNX encoder, then parametric UMAP placement, then neighbours.
  - Models are exported to ONNX for CPU hosting. FAISS uses IVF-PQ so 1M vectors fit in a small RAM budget.
- **Frontend** (`web/`), built with React, Vite, three.js, react-three-fiber and drei:
  - **Semantic zoom in 3D:**
    - From far away, every galaxy is an additive-blended point sprite coloured by morphology. Together they look like glowing nebulae; this is the 3D version of the density map.
    - Up close, octree nodes near the camera swap their points for **instanced billboards** textured from the atlas pages. These always face the camera, and a custom shader cross-fades them in.
    - A screen-space budget caps the number of billboards at about 30–50k, so the frame rate holds on laptop GPUs.
  - **Navigation:** orbit mode for overview and fly mode (WASD + mouse). Clicking a galaxy runs a "fly to" transition.
  - A **2D minimap** in the corner shows the camera frustum. Clicking it teleports the camera.
  - **Space toggle:** an animated morph between similarity space and cosmic space. Each galaxy's position is interpolated in the vertex shader, so there are no per-frame CPU updates.
  - **Picking:** a GPU ID buffer (an off-screen render of galaxy IDs) finds the clicked galaxy cheaply among 1M points.
  - **Side panel:** full image, properties, 12 look-alikes (with lines drawn to them in 3D), and Aladin Lite v3 at the galaxy's sky position.
  - **Lasso:** draw a 2D lasso on screen. Points are projected to the screen, and those inside the polygon are selected in a Web Worker. D3 histograms show the selection stats. A "selection depth" slider limits it to the front N units.
  - **Colour modes:** morphology, colour, redshift and anomaly. Text-search hits glow and the camera frames them.
  - **Story mode:** camera splines with captions. The theme is dark and minimal, with bloom post-processing kept subtle.
- **UI process:** since no UI exists yet, run the `ui-consistency:design` step to agree the page layout first. Then run `finding-patterns → planning → implementing → verifying` for each page: atlas, side panel, review/labelling mode and story mode.

## Phase 8: Scale to ~1M (weeks 14–16)
- Ingest about 700k more galaxies, deduplicated against GZ DECaLS by RA/Dec.
- Embed them with the frozen best encoder on Kaggle, which takes a few GPU-hours.
- Placement: either rerun full 3D UMAP on 1M with cuML on GPU (cleaner global structure) or place the new galaxies with parametric UMAP (keeps the 300k map stable). **Recommendation:** rerun cuML UMAP for the release and keep parametric UMAP for live uploads.
- Morphology colours for the unlabeled galaxies come from the vote-fraction probe's predictions. Cosmic positions use photo-z.
- Regenerate the octrees, texture pages and columns.
- Stress test: 1M points, two position sets (24 MB of float32) plus attributes on the GPU. Check the frame rate on an integrated GPU, and offer a lower-detail fallback when it drops.

## Phase 9: Deploy, write-up and release (weeks 16–18)
- **Hosting decision** (deferred until now):
  - Free path: HF Spaces for the API, with tiles and the site on HF datasets, GitHub Pages or R2.
  - AWS path: S3 + CloudFront for tiles and the site, and the API on Lambda or ECS Fargate in ap-southeast-2. This part follows the AWS guidance in your CLAUDE.md.
- Model cards and dataset cards on the HF Hub. A reproducibility README with one command per phase.
- The write-up: method, ablation table, label-efficiency plots, photo-z metrics, anomaly gallery, what didn't work, and limitations (e.g. Zoobot comparability, catalog selection effects).

---

## Model training inventory (12 trainings, not counting probes)
1. SimCLR ablation grid ×6
2. SimCLR R50
3. BYOL R50
4. DINO ViT-S
5. MAE ViT-S (stretch)
6. DINOv2 continued pre-training (stretch)
7. Vote-fraction probes and heads, many cheap runs
8. Active-learning anomaly finder, 3–4 rounds
9. Photo-z mixture density network
10. LiT text-image model
11. Parametric UMAP net
12. (Optional) full fine-tune of the best encoder on GZ votes, compared with Zoobot

**GPU budget:** 79 GPU-h in total: 59 core, 8 stretch and 12 optional. Core is 56.5 h on Kaggle plus 2.5 h on Colab.

## Two-week GPU schedule

The two weeks start once the Phase 4 training code passes a short Colab smoke test. "Week" means a Kaggle quota week. Each config's `compute.week` field holds this schedule, and `python -m galaxy_atlas ledger` prints the totals per week and flags any week over 30 h.

**Before the clock starts (no GPU quota used):** prepare Galaxy10 and GZ DECaLS in **CPU-only Kaggle sessions**, which don't count against the GPU quota, then save the shards as a Kaggle Dataset. Download the ~700k expansion cutouts the same way during week 1–2.

**Week 1 — Kaggle 30.0 h / 30, Colab 3 h**

| Day | Kaggle (T4×2) | Hours | Colab (T4) |
|---|---|---|---|
| 1 | Frozen baselines: DINOv2 S/B, Zoobot, random ResNet-50 → first results table | 1.5 | — |
| 1–2 | Augmentation ablation: 6 variants × 3 seeds = 18 runs of ~0.5 h, one background session | 9 | — |
| 2 | **Decision gate:** read the ablation table and fix the augmentation set S1–S3 will use | 0 | — |
| 3–4 | S1 SimCLR ResNet-50 (two ~6 h sessions) | 12 | F1 DINOv2 continued pre-training, part 1 (optional) — 3 h |
| 5–7 | S3 DINO ViT-S, first half | 7.5 | — |

**Week 2 — Kaggle 28.0 h / 30 (2 h buffer), Colab 4 h**

| Day | Kaggle (T4×2) | Hours | Colab (T4) |
|---|---|---|---|
| 8–9 | S3 DINO ViT-S, second half | 7.5 | F1 part 2 (optional) — 3 h |
| 9–11 | S2 BYOL ResNet-50 | 12 | — |
| 12 | Embed Galaxy10 + 300k with S1–S3, evaluate → **headline table**, pick the best encoder | 1.5 | — |
| 12–13 | LiT text search (2 h), parametric UMAP (1 h), on the best encoder | 3 | Photo-z (0.5 h), anomaly scores + active learning (0.5 h) |
| 13–14 | Embed the ~1M set with the best encoder | 4 | — |

**Week 3 (only if wanted):** S4 MAE (8 h) and the full fine-tune against Zoobot (6 h), 14 Kaggle hours in total. S4 could instead run on Colab during weeks 1–2, because it doesn't depend on the ablation.

**The estimates are not measured yet.** The first ablation run on day 1 measures real throughput on T4×2. If one run takes more than ~0.6 h, update the `gpu_hours` values and rerun the ledger before S1 starts. If the budget runs over, cut in this order:
1. F1 (optional).
2. S2 BYOL down to 50 epochs.
3. S3 down to 60 epochs.

The baselines, the ablations and S1 are never cut, because the headline result depends on them.

**Caveats that come with the cheaper settings:**
- *ImageNet initialisation:* the headline becomes "ImageNet weights adapted to galaxies by astronomy-aware SSL, against DINOv2". The write-up should say so. The random ResNet-50 floor and the scratch-trained ablations keep the augmentation result clean.
- *ViT-S/16 at 96 px:* this gives only 6×6 tokens for global crops and 3×3 for 48 px local crops. MAE then masks 75% of 36 patches, leaving 9 visible. That's coarse, and the ViT runs (S3, S4) may be held back compared with the ResNets. Patch size 8 would give 12×12 tokens, at roughly 4× the attention cost. If the ViT numbers come out unexpectedly weak, this is the first place to look.

## Verification
- **Unit tests** (`pytest`):
  - Augmentations are rotation-consistent and keep flux non-negative.
  - Splits are disjoint and the leakage crossmatch is empty.
  - Every galaxy appears in exactly one octree leaf.
  - Texture-atlas UV lookups map to the right thumbnail.
  - The cosmic coordinate conversion matches astropy reference values.
  - The API contract holds (FastAPI TestClient).
- **Per-phase gates:**
  - Phase 3's map shows visible morphology clusters, checked by eye against Galaxy10 colours.
  - Every encoder passes through the same `eval/report.py` table.
  - The SSL runs beat a random-init encoder; this sanity check catches broken augmentations.
- **End to end:**
  - Run the FastAPI app and the Vite dev server locally.
  - In the built-in browser:
    - Fly from the glowing overview to textured billboards.
    - Click a galaxy: 12 neighbours with 3D links, and the Aladin view.
    - Lasso a region and check the stats.
    - Toggle similarity ↔ cosmic space.
    - Run a text search ("ring galaxy").
    - Play a story tour.
  - Check the frame rate at 1M points on an integrated GPU (the laptop's Intel UHD) and a discrete one.
- **Research integrity:** fixed seeds, configs committed and W&B run links in the results table. Report the mean ± std over 3 probe seeds.
