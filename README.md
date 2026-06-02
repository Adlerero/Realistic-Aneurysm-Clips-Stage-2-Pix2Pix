# Stage 2 — Pix2Pix Local Refinement of Aneurysm Clips

Local, **position-locked** photorealistic refinement of the surgical-clip region in
synthetic cerebral-aneurysm renders, for downstream **6-DoF pose estimation**.

This repository is part of a two-stage image-to-image pipeline developed within the
neurosurgery research project led by **Dr. Ricardo Abel Espinosa Loera**
(Universidad Panamericana Aguascalientes / Harvard Medical School / Brigham and
Women's Hospital). The goal of the overall project is to estimate the 6-DoF pose of
metallic aneurysm clips from images, training on synthetic data that has been made to
look like real microscope footage.

---

## The two-stage pipeline

| Stage | Method | What it does | Constraint |
|-------|--------|--------------|------------|
| **Stage 1** | CUT (Contrastive Unpaired Translation) | Transfers the visual *style* of real microscope frames (MACS dataset) onto synthetic PyVista/VTK renders | Global — can alter the whole scene, **including the clip position** |
| **Stage 2** *(this repo)* | Pix2Pix (conditional GAN) | Refines **only the clip region + its immediate surroundings**, while keeping the clip pixel-locked in place | Local — clip position is guaranteed unchanged |

**Why Stage 2 exists.** Stage 1 makes the scene look real but is free to move or distort
the clip. If the clip moves, the 6-DoF pose ground truth (rendered from the known camera
and clip transform) is no longer valid. Stage 2 fixes this: it improves the realism of the
clip and its immediate neighborhood **without ever moving it**, so the original pose labels
remain exact.

---

## The core guarantee: the clip cannot move

The clip-lock is **mechanical, not learned**. The network output is hard-composited with
the background through a soft alpha mask derived from the clip mask:

```
out = alpha * G(X, mask) + (1 - alpha) * base
```

- `G(X, mask)` — the U-Net generator's RGB output, conditioned on the synthetic image `X`
  and the binary clip mask.
- `alpha` — the clip mask, **dilated** (`dilate_px`, to include the immediate surroundings)
  and **gaussian-feathered** (`feather_px`, for seamless blending).
- `base` — the untouched background (synthetic `X`, or the Stage-1 output; see
  `composite.background_source`).

**Outside the masked region, `alpha = 0`, so `out == base` pixel-for-pixel.** The clip's
location therefore cannot change, regardless of what the generator learns. This is verified
in testing (max difference outside the clip = `0.000`, exactly).

The discriminator's "real" target is composited the **same way**
(`y_tgt = alpha * Y_cut + (1 - alpha) * base`), so real and fake share identical
backgrounds and the PatchGAN is forced to judge **clip realism only**, not background
differences.

---

## Generator losses

The generator is trained with three terms:

| Term | Weight | Purpose |
|------|--------|---------|
| Adversarial (LSGAN) | 1 | Push the clip region toward the realistic distribution |
| Masked L1 vs `Y_cut` | `lambda_L1 = 100` | Match the realistic appearance from Stage 1 inside the clip |
| Masked **edge** loss vs `X` | `lambda_edge = 10` | Match image gradients to the *synthetic* `X` inside the clip — **locks geometry/position** even if Stage 1 had shifted the clip |

The edge loss is the safeguard against subtle misalignment: appearance is pulled toward
the realistic target, but the *shape and position* are pinned to the synthetic source.

---

## Repository structure

```
.
├── model_stage2.py        # U-Net generator, PatchGAN discriminator, composite + masked losses
├── datasets_stage2.py     # Pix2PixClipDataset (loads X / Y_cut / mask triplets) + split_ids
├── train_stage2.py        # Training loop (AMP, LR decay, checkpoints, TensorBoard, optional W&B)
├── inference_stage2.py    # Apply the trained refiner to a folder; carries pose JSON forward
├── config_stage2.yaml     # All hyperparameters and paths
├── requirements.txt
└── README.md
```

---

## Installation

```bash
conda create -n clips2 python=3.10
conda activate clips2

# requirements.txt pins the exact, mutually-compatible versions from the tested
# environment, including the CUDA 12.1 builds of torch / torchvision.
pip install -r requirements.txt
```

Developed and tested on: Windows 11, RTX 4050 Laptop (6 GB VRAM), Python 3.10,
torch 2.1.0+cu121, torchvision 0.16.0+cu121, numpy 1.24.3.

> **Note:** `numpy` is pinned to `1.24.3` on purpose — numpy 2.x is incompatible with
> torch 2.1.0. If your machine uses a different CUDA version, adjust the `--extra-index-url`
> and the `+cuXXX` tags in `requirements.txt`.

---

## Data layout

The dataset is organized by a per-sample numeric `id` (e.g. `001`). Two folders are used,
configured in `config_stage2.yaml`:

```
data/
├── x/                     # x_dir
│   ├── 001.png            # X      : synthetic render (with clip)
│   ├── 001_mask.png       # mask   : binary clip mask (white = clip)
│   ├── 001.json           # pose   : 6-DoF ground truth (quaternion + translation)
│   └── ...
└── cut/                   # cut_dir
    ├── 001_translated.png # Y_cut  : Stage-1 (CUT) output for the same id
    └── ...
```

File-naming suffixes (`mask_suffix`, `cut_suffix`, etc.) are configurable in the YAML.
The `.json` pose files are **not used during training** (the refiner only needs X / Y_cut /
mask); they are copied forward unchanged during inference, since the clip never moves.

**Before training**, generate the `Y_cut` images by running Stage-1 inference and saving
the outputs as `{id}_translated.png` into `cut_dir`.

---

## Usage

### Training

```bash
python train_stage2.py config_stage2.yaml --device cuda
# resume from a checkpoint:
python train_stage2.py config_stage2.yaml --device cuda --resume ./checkpoints/stage2/latest.pt
```

Checkpoints are written to `checkpoint.save_dir` (default `./checkpoints/stage2`):
`latest.pt`, `best.pt` (lowest validation masked-L1), and periodic `epoch_NNN.pt`.
Training curves, per-epoch averages, the validation masked-L1, and sample grids
(`X | Y_cut | fake | alpha`) are logged to TensorBoard under `logging.log_dir`:

```bash
tensorboard --logdir ./logs/stage2
```

The same metrics and sample images are also logged to **Weights & Biases** when
`logging.wandb: true` (set `wandb_project` / `wandb_entity` in the config, and run
`wandb login` first).

### Inference

```bash
python inference_stage2.py config_stage2.yaml \
    --checkpoint ./checkpoints/stage2/best.pt \
    --x-dir   ./data/x \
    --cut-dir ./data/cut \
    --out-dir ./data/refined \
    --device  cuda
```

For each `id`, this writes the refined image and **copies the original `{id}.json` pose**
to the output folder — so the refined set is immediately usable for training a pose
predictor with valid ground truth.

---

## Key configuration knobs

All in `config_stage2.yaml`:

- **`composite.background_source`** — `'X'` (default; keep the synthetic background untouched,
  the most literal "only the clip" behavior) or `'cut'` (use the realistic Stage-1 background;
  the clip is still locked, and this often generalizes better for the downstream pose
  predictor). Pose GT is valid in both cases since only the clip position matters.
- **`composite.dilate_px` / `feather_px`** — how far the editable region extends beyond the
  clip, and how soft the blend boundary is.
- **`training.lambda_L1` / `lambda_edge`** — appearance vs. geometry trade-off. Raise
  `lambda_edge` if you observe any clip misalignment.
- **`dataset.image_size`** — `256` fits comfortably in 6 GB at `batch_size: 4`. For `512`,
  drop `batch_size` to `1` (the generator is fully convolutional, so a model trained at 256
  can also run inference at 512).
- **`dataloader.num_workers`** — on Windows, set to `0` if you hit DataLoader issues
  (the scripts already guard `if __name__ == '__main__'`).

---

## Status & verification

Implemented and smoke-tested end-to-end (model build, forward/backward, dataset loading,
one full training iteration, and the clip-lock guarantee). **Quantitative results
(e.g. FID, downstream pose accuracy) are pending training on the full dataset** and are not
yet included here.

Verified so far:
- Generator ≈ 54.4 M params, Discriminator ≈ 2.77 M params (70×70 PatchGAN).
- Forward / backward pass at 256 px and 512 px.
- Clip-lock: max pixel difference outside the clip region = `0.000`.
- One full `D`-step + `G`-step training iteration on a sample dataset.

---

## Next step (Stage 3)

Train the 6-DoF pose predictor (e.g. YOLOv8 / RT-DETR / Swin-T comparison) on the refined
images together with the carried-over JSON pose labels.
