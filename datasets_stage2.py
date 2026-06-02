"""
Dataset for Stage 2 Pix2Pix (local clip refinement).

Carga TRIOS por muestra:
    X      : imagen sintetica original  ({id}.png en x_dir)
    Y_cut  : salida del Stage 1 / CUT    ({id}{cut_suffix}.png en cut_dir)
    mask   : mascara binaria del clip    ({id}{mask_suffix}.png en x_dir)

La augmentation geometrica se aplica de forma IDENTICA a X, Y y mask (flip
conjunto), de modo que el trio queda perfectamente alineado. Durante el
entrenamiento del traductor NO se usa la pose, asi que el flip no invalida
nada (la pose solo se arrastra en inferencia, sobre la imagen original).

Normalizacion: X e Y -> [-1, 1] (rango de Tanh). mask -> {0,1} en 1 canal.
"""

import os
import random
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF


_EXCLUDE_SUFFIXES = ('_bg', '_mask', '_cut', '_translated', '_depth', '_normal')


def _to_tensor_minus1_1(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> tensor (3,H,W) en [-1,1]."""
    t = TF.to_tensor(img)            # [0,1]
    return t * 2.0 - 1.0             # [-1,1]


def _mask_to_tensor(img: Image.Image, thr: int = 127) -> torch.Tensor:
    """PIL -> tensor (1,H,W) binario {0,1}."""
    arr = np.array(img.convert('L'))
    bin_arr = (arr > thr).astype(np.float32)
    return torch.from_numpy(bin_arr).unsqueeze(0)


class Pix2PixClipDataset(Dataset):
    def __init__(self, config: dict, ids: Optional[List[str]] = None, is_train: bool = True):
        d = config['dataset']
        self.x_dir = Path(d['x_dir'])
        self.cut_dir = Path(d.get('cut_dir', d['x_dir']))
        self.image_size = d['image_size']
        self.x_suffix = d.get('x_suffix', '')
        self.mask_suffix = d.get('mask_suffix', '_mask')
        self.cut_suffix = d.get('cut_suffix', '_translated')
        self.mask_threshold = d.get('mask_threshold', 127)
        self.is_train = is_train

        aug = config.get('augmentation', {})
        self.random_flip = aug.get('random_flip', True) and is_train

        # --- Descubrir ids validos (que tengan X, mask y cut) ---
        if ids is not None:
            self.ids = ids
        else:
            self.ids = self._discover_ids()

        if len(self.ids) == 0:
            raise ValueError(
                f"No se encontraron trios validos en:\n"
                f"  x_dir   = {self.x_dir}\n"
                f"  cut_dir = {self.cut_dir}\n"
                f"Revisa que existan {{id}}.png, {{id}}{self.mask_suffix}.png y "
                f"{{id}}{self.cut_suffix}.png. Genera los _cut con el inference del Stage 1."
            )

        split = 'train' if is_train else 'val'
        print(f"[Pix2PixClipDataset/{split}] {len(self.ids)} trios (X, Y_cut, mask)")

    # ------------------------------------------------------------------
    def _stem_is_base_image(self, p: Path) -> bool:
        name = p.stem
        return not any(name.endswith(s) for s in _EXCLUDE_SUFFIXES)

    def _cut_path(self, stem: str) -> Optional[Path]:
        cand = [
            self.cut_dir / f"{stem}{self.cut_suffix}.png",
            self.cut_dir / f"{stem}.png",
            self.cut_dir / f"{stem}{self.cut_suffix}.jpg",
        ]
        for c in cand:
            if c.is_file():
                return c
        return None

    def _mask_path(self, stem: str) -> Optional[Path]:
        cand = [self.x_dir / f"{stem}{self.mask_suffix}.png",
                self.x_dir / f"{stem}{self.mask_suffix}.jpg"]
        for c in cand:
            if c.is_file():
                return c
        return None

    def _discover_ids(self) -> List[str]:
        ids = []
        skipped = 0
        for p in sorted(self.x_dir.glob('*.png')):
            if not self._stem_is_base_image(p):
                continue
            stem = p.stem
            if self._mask_path(stem) is None or self._cut_path(stem) is None:
                skipped += 1
                continue
            ids.append(stem)
        if skipped:
            print(f"[Pix2PixClipDataset] Aviso: {skipped} imagenes sin mask o sin _cut (omitidas)")
        return ids

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.ids)

    def _load_resized(self, path: Path, is_mask: bool) -> Image.Image:
        img = Image.open(path)
        resample = Image.NEAREST if is_mask else Image.BILINEAR
        return img.resize((self.image_size, self.image_size), resample)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stem = self.ids[idx]
        x_img = self._load_resized(self.x_dir / f"{stem}.png", is_mask=False).convert('RGB')
        y_img = self._load_resized(self._cut_path(stem), is_mask=False).convert('RGB')
        m_img = self._load_resized(self._mask_path(stem), is_mask=True)

        x = _to_tensor_minus1_1(x_img)
        y = _to_tensor_minus1_1(y_img)
        m = _mask_to_tensor(m_img, self.mask_threshold)

        # Flip horizontal CONJUNTO (mantiene alineacion X/Y/mask)
        if self.random_flip and random.random() < 0.5:
            x = torch.flip(x, dims=[2])
            y = torch.flip(y, dims=[2])
            m = torch.flip(m, dims=[2])

        return {'x': x, 'y': y, 'mask': m, 'id': stem}


def split_ids(config: dict, val_fraction: float = 0.1, seed: int = 42):
    """Divide ids en train/val de forma determinista."""
    tmp = Pix2PixClipDataset(config, ids=None, is_train=True)
    ids = list(tmp.ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, int(len(ids) * val_fraction)) if len(ids) > 1 else 0
    val_ids = ids[:n_val]
    train_ids = ids[n_val:] if n_val < len(ids) else ids
    return train_ids, val_ids
