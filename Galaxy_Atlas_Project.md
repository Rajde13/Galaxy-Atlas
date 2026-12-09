# Galaxy Atlas: an interactive map of a million galaxies

An astrophysics + data science + ML project that is interactive and visually striking.

## Core idea

Use self-supervised learning to teach a model what galaxies look like without labels. Then lay every galaxy out on a 2D map where position means visual similarity. Spirals, ellipticals, mergers, edge-on disks and rare oddities form their own regions, and users can zoom from the whole cloud down to individual galaxy images, Google Maps-style.

## Pipeline

```
Galaxy images ──> Self-supervised encoder ──> Embeddings (one vector per galaxy)
                                                   │
                     ┌─────────────────────────────┼─────────────────────────────┐
                     ▼                             ▼                             ▼
              UMAP 2D layout               Similarity search               Anomaly score
         (similar shapes cluster)          (FAISS neighbors)           (find the weird ones)
                     │                             │                             │
                     └─────────────────────────────┼─────────────────────────────┘
                                                   ▼
                     Zoomable web atlas (map tiles, click panels, guided tours)
```

## Data

- **Start small:** Galaxy10 DECaLS, about 17.7k images in 10 labeled classes. Quick to download and good for testing the pipeline.
- **Scale up:** Galaxy Zoo DECaLS, roughly 300k galaxies with volunteer morphology votes. More cutouts are available from the DESI Legacy Survey.

## ML components

1. **Baseline:** Get embeddings from a frozen, general-purpose pretrained vision model (e.g. DINOv2). This gives a working map on day one.
2. **Custom encoder:** Train a self-supervised encoder (SimCLR or BYOL) with augmentations designed for astronomy:
   - Random rotations and flips (a galaxy has no "up")
   - PSF blur, noise and dimming to simulate fainter or more distant galaxies
3. **Evaluation:** Train a linear probe on the embeddings to predict Galaxy Zoo vote fractions, and compare against the generic baseline. Also report kNN accuracy on Galaxy10 classes. The headline result: "an astronomy-aware encoder beats a general-purpose one by X%."
4. **Anomaly detection:** Score each galaxy by how isolated it is in embedding space (kNN distance or Isolation Forest). The top scores tend to be mergers, ring galaxies, gravitational lenses and image artifacts. These feed a "weirdest galaxies" tour.
5. **Optional:** Text search ("show me ring galaxies") using a CLIP-style model that links text and images.

## Visual experience

- **Semantic zoom:** Zoomed out, a glowing density map colored by morphology. Zoomed in, dots turn into real galaxy thumbnails, served as image tiles.
- **Click a galaxy:** A side panel with the full-resolution image, properties, its 12 nearest look-alikes, and a link to its real position on the sky via Aladin Lite.
- **Lasso a region:** Stats for the selection (e.g. "83% barred spirals, median redshift 0.07").
- **Color modes:** Morphology, color, redshift, anomaly score.
- **Story mode:** Guided fly-throughs, e.g. "from smooth ellipticals to grand-design spirals."
- **Aesthetic:** Dark, minimal UI so the galaxies carry the visuals.

## Tech stack

| Layer | Tools |
|---|---|
| Training | PyTorch on Kaggle / Colab GPUs (free tiers are enough for Galaxy10 and for embedding ~300k images) |
| Astro data | `astropy`, `astroquery`, Legacy Survey cutout service |
| Layout and search | `umap-learn` (parametric UMAP to place new galaxies), FAISS |
| Anomaly detection | scikit-learn (Isolation Forest / kNN distance) |
| Backend | FastAPI for search and inference |
| Frontend | React + deck.gl (bitmap tile layer for thumbnails, scatterplot layer for points), Aladin Lite, D3 for charts |
| Hosting | Static storage for tiles; Hugging Face Spaces for the backend |

## What makes it stand out

- A real research result: custom SSL encoder vs. general-purpose baseline, with ablations on the augmentations.
- Discoveries: a curated set of anomalies found by the model.
- Engineering at scale: smooth interaction with ~300k images via tiling and precomputation.
- A public demo, a clean repo, and a write-up explaining what worked and what didn't.
