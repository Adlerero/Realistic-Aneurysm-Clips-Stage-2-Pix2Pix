"""
Inference Stage 2: refina la region del clip usando el modelo Pix2Pix entrenado.

Garantiza la misma composicion que en entrenamiento:
    out = alpha * G([X, mask]) + (1 - alpha) * base
de modo que el clip queda EXACTAMENTE en la posicion de X (pose valida).

Uso programatico:
    from inference_stage2 import Stage2Inference
    inf = Stage2Inference('./checkpoints/stage2/best.pt', 'config_stage2.yaml')
    out = inf.refine('001.png', '001_mask.png', cut_path='001_translated.png')
    out.save('001_refined.png')

Uso por carpeta (arrastra tambien el .json de pose al output):
    python inference_stage2.py config_stage2.yaml \
        --checkpoint ./checkpoints/stage2/best.pt \
        --x-dir   ./data/test \
        --cut-dir ./translated_outputs \
        --out-dir ./refined_outputs
"""

import argparse
import shutil
from pathlib import Path
from typing import Optional, Union

import yaml
import numpy as np
import torch
from PIL import Image

from model_stage2 import define_G, make_soft_alpha, composite


def _load_rgb(path, size):
    img = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    t = torch.from_numpy(np.array(img).astype(np.float32) / 255.0).permute(2, 0, 1)
    return t * 2.0 - 1.0  # [-1,1]


def _load_mask(path, size, thr=127):
    arr = np.array(Image.open(path).convert('L').resize((size, size), Image.NEAREST))
    m = (arr > thr).astype(np.float32)
    return torch.from_numpy(m).unsqueeze(0)


class Stage2Inference:
    def __init__(self, checkpoint_path: str, config_path: str, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.G = define_G(self.config).to(self.device)
        ck = torch.load(checkpoint_path, map_location=self.device)
        state = ck['G'] if 'G' in ck else ck.get('model_state_dict', ck)
        self.G.load_state_dict(state)
        self.G.eval()

        self.size = self.config['dataset']['image_size']
        self.comp = self.config['composite']
        print(f"[Stage2Inference] checkpoint: {checkpoint_path} | device: {self.device}")

    @torch.no_grad()
    def refine(self, x_path, mask_path, cut_path: Optional[str] = None,
               out_size: Optional[int] = None) -> Image.Image:
        x = _load_rgb(x_path, self.size).unsqueeze(0).to(self.device)
        m = _load_mask(mask_path, self.size, self.config['dataset'].get('mask_threshold', 127)) \
            .unsqueeze(0).to(self.device)

        if self.comp['background_source'] == 'cut':
            if cut_path is None:
                raise ValueError("background_source='cut' requiere cut_path (salida del Stage 1).")
            base = _load_rgb(cut_path, self.size).unsqueeze(0).to(self.device)
        else:
            base = x

        alpha = make_soft_alpha(m, self.comp['dilate_px'], self.comp['feather_px'])
        g_raw = self.G(torch.cat([x, m], dim=1))
        fake = composite(g_raw, base, alpha)

        out = ((fake[0] + 1.0) / 2.0).clamp(0, 1)
        out = (out * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        img = Image.fromarray(out)
        if out_size and out_size != self.size:
            img = img.resize((out_size, out_size), Image.BILINEAR)
        return img

    def refine_directory(self, x_dir, out_dir, cut_dir=None, copy_pose_json: bool = True):
        x_dir = Path(x_dir); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        cut_dir = Path(cut_dir) if cut_dir else x_dir
        d = self.config['dataset']
        mask_suffix, cut_suffix = d.get('mask_suffix', '_mask'), d.get('cut_suffix', '_translated')
        exclude = ('_bg', '_mask', '_cut', '_translated', '_depth', '_normal')

        stems = [p.stem for p in sorted(x_dir.glob('*.png'))
                 if not any(p.stem.endswith(s) for s in exclude)]
        print(f"[Stage2Inference] refinando {len(stems)} imagenes...")

        for stem in stems:
            mask_path = x_dir / f"{stem}{mask_suffix}.png"
            if not mask_path.is_file():
                print(f"  [skip] sin mask: {stem}"); continue
            cut_path = None
            if self.comp['background_source'] == 'cut':
                for c in (cut_dir / f"{stem}{cut_suffix}.png", cut_dir / f"{stem}.png"):
                    if c.is_file():
                        cut_path = c; break
                if cut_path is None:
                    print(f"  [skip] sin _cut: {stem}"); continue

            img = self.refine(x_dir / f"{stem}.png", mask_path, str(cut_path) if cut_path else None)
            img.save(out_dir / f"{stem}_refined.png")

            # Arrastrar la pose: el clip no se movio, asi que el GT sigue valido.
            if copy_pose_json:
                src_json = x_dir / f"{stem}.json"
                if src_json.is_file():
                    shutil.copy(src_json, out_dir / f"{stem}.json")
        print(f"[Stage2Inference] listo -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config', type=str)
    ap.add_argument('--checkpoint', type=str, required=True)
    ap.add_argument('--x-dir', type=str, required=True)
    ap.add_argument('--cut-dir', type=str, default=None)
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    inf = Stage2Inference(args.checkpoint, args.config, args.device)
    inf.refine_directory(args.x_dir, args.out_dir, args.cut_dir)


if __name__ == '__main__':
    main()
