"""
Stage 2 training: Pix2Pix LOCAL refinement of the clip region.

Uso:
    python train_stage2.py config_stage2.yaml --device cuda
    python train_stage2.py config_stage2.yaml --device cuda --resume ./checkpoints/stage2/latest.pt

Flujo por batch:
    g_raw = G([X, mask])
    fake  = alpha * g_raw + (1-alpha) * base      <- el clip queda anclado por 'alpha'
    y_tgt = alpha * Y_cut + (1-alpha) * base      <- mismo fondo que fake (evita que D
                                                     gane mirando el fondo)
    D: real=[X, y_tgt] vs fake=[X, fake.detach()]
    G: adversarial + lambda_L1 * masked_L1(fake, y_tgt) + lambda_edge * masked_edge(fake, X)
"""

import os
import sys
import argparse
from pathlib import Path

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils

from model_stage2 import (
    define_G, define_D, GANLoss, count_parameters,
    make_soft_alpha, composite, masked_l1, masked_edge_loss,
)
from datasets_stage2 import Pix2PixClipDataset, split_ids


# ----------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = False):
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def lambda_lr(epoch: int, n_epochs: int, n_epochs_decay: int) -> float:
    """Constante hasta n_epochs, luego decae linealmente a 0 (estilo pix2pix)."""
    if epoch < n_epochs:
        return 1.0
    return max(0.0, 1.0 - float(epoch - n_epochs) / float(max(1, n_epochs_decay)))


def denorm(t: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> [0,1] para visualizar/guardar."""
    return ((t + 1.0) / 2.0).clamp(0.0, 1.0)


def pick_base(x: torch.Tensor, y: torch.Tensor, source: str) -> torch.Tensor:
    return y if source == 'cut' else x


# ----------------------------------------------------------------------------
def build_loaders(config):
    train_ids, val_ids = split_ids(config, config['dataset'].get('val_fraction', 0.1),
                                   config['reproducibility']['seed'])
    train_ds = Pix2PixClipDataset(config, ids=train_ids, is_train=True)
    val_ds = Pix2PixClipDataset(config, ids=val_ids, is_train=False) if len(val_ids) else None

    nw = config['dataloader']['num_workers']
    train_loader = DataLoader(
        train_ds, batch_size=config['training']['batch_size'], shuffle=True,
        num_workers=nw, pin_memory=config['dataloader']['pin_memory'],
        persistent_workers=config['dataloader']['persistent_workers'] and nw > 0,
        drop_last=False,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, val_loader


@torch.no_grad()
def validate(G, val_loader, device, comp_cfg):
    if val_loader is None:
        return None
    G.eval()
    total, n = 0.0, 0
    for batch in val_loader:
        x = batch['x'].to(device); y = batch['y'].to(device); m = batch['mask'].to(device)
        alpha = make_soft_alpha(m, comp_cfg['dilate_px'], comp_cfg['feather_px'])
        base = pick_base(x, y, comp_cfg['background_source'])
        g_raw = G(torch.cat([x, m], dim=1))
        fake = composite(g_raw, base, alpha)
        y_tgt = composite(y, base, alpha)
        total += masked_l1(fake, y_tgt, alpha).item()
        n += 1
    G.train()
    return total / max(1, n)


def save_samples(writer, x, y, fake, alpha, step, n, wandb_mod=None, epoch=None):
    n = min(n, x.size(0))
    rows = []
    for i in range(n):
        rows += [denorm(x[i]), denorm(y[i]), denorm(fake[i]), alpha[i].repeat(3, 1, 1).clamp(0, 1)]
    grid = vutils.make_grid(torch.stack(rows), nrow=4)
    writer.add_image('samples/X__Ycut__fake__alpha', grid, step)
    if wandb_mod is not None:
        img = grid.mul(255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        wandb_mod.log({'samples/X__Ycut__fake__alpha':
                       wandb_mod.Image(img, caption='X | Y_cut | fake | alpha'),
                       'epoch': epoch})


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    set_seed(config['reproducibility']['seed'], config['reproducibility'].get('deterministic', False))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    tr = config['training']
    comp_cfg = config['composite']
    ck_dir = Path(config['checkpoint']['save_dir']); ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(config['logging']['log_dir']); log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))

    use_wandb = config['logging'].get('wandb', False)
    if use_wandb:
        try:
            import wandb
            wandb.init(project=config['logging']['wandb_project'],
                       entity=config['logging'].get('wandb_entity'), config=config)
        except Exception as e:
            print(f"[wandb] desactivado ({e})"); use_wandb = False

    # --- Modelos ---
    G = define_G(config).to(device)
    D = define_D(config).to(device)
    gt, gtr = count_parameters(G); dt, dtr = count_parameters(D)
    print(f"[G] params: {gt:,} (trainable {gtr:,})")
    print(f"[D] params: {dt:,} (trainable {dtr:,})")

    criterion_gan = GANLoss(tr['gan_mode']).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=tr['lr'], betas=(tr['beta1'], tr['beta2']))
    opt_D = torch.optim.Adam(D.parameters(), lr=tr['lr'], betas=(tr['beta1'], tr['beta2']))

    total_epochs = tr['n_epochs'] + tr['n_epochs_decay']
    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, lambda e: lambda_lr(e, tr['n_epochs'], tr['n_epochs_decay']))
    sched_D = torch.optim.lr_scheduler.LambdaLR(opt_D, lambda e: lambda_lr(e, tr['n_epochs'], tr['n_epochs_decay']))

    use_amp = tr.get('mixed_precision', True) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch, global_step, best_val = 0, 0, float('inf')
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device)
        G.load_state_dict(ck['G']); D.load_state_dict(ck['D'])
        opt_G.load_state_dict(ck['opt_G']); opt_D.load_state_dict(ck['opt_D'])
        start_epoch = ck.get('epoch', 0) + 1
        global_step = ck.get('global_step', 0)
        best_val = ck.get('best_val', float('inf'))
        print(f"[Resume] desde epoch {start_epoch} (best_val={best_val:.4f})")

    train_loader, val_loader = build_loaders(config)
    print(f"[Data] {len(train_loader)} batches/epoch")

    clip_norm = tr.get('gradient_clip', 0.0)

    for epoch in range(start_epoch, total_epochs):
        G.train(); D.train()
        running = {'D': 0.0, 'G_gan': 0.0, 'G_l1': 0.0, 'G_edge': 0.0}

        for it, batch in enumerate(train_loader):
            x = batch['x'].to(device, non_blocking=True)
            y = batch['y'].to(device, non_blocking=True)
            m = batch['mask'].to(device, non_blocking=True)

            alpha = make_soft_alpha(m, comp_cfg['dilate_px'], comp_cfg['feather_px'])
            base = pick_base(x, y, comp_cfg['background_source'])

            # ---- Forward G y composicion (clip anclado) ----
            with torch.cuda.amp.autocast(enabled=use_amp):
                g_raw = G(torch.cat([x, m], dim=1))
                fake = composite(g_raw, base, alpha)
                y_tgt = composite(y, base, alpha)   # mismo fondo que 'fake'

            # ---- Update D ----
            opt_D.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred_real = D(torch.cat([x, y_tgt], dim=1))
                pred_fake = D(torch.cat([x, fake.detach()], dim=1))
                loss_D = 0.5 * (criterion_gan(pred_real, True) + criterion_gan(pred_fake, False))
            scaler.scale(loss_D).backward()
            if clip_norm > 0:
                scaler.unscale_(opt_D); nn.utils.clip_grad_norm_(D.parameters(), clip_norm)
            scaler.step(opt_D)

            # ---- Update G ----
            opt_G.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred_fake_g = D(torch.cat([x, fake], dim=1))
                loss_G_gan = criterion_gan(pred_fake_g, True)
                loss_G_l1 = masked_l1(fake, y_tgt, alpha) * tr['lambda_L1']
                loss_G_edge = masked_edge_loss(fake, x, alpha) * tr['lambda_edge']
                loss_G = loss_G_gan + loss_G_l1 + loss_G_edge
            scaler.scale(loss_G).backward()
            if clip_norm > 0:
                scaler.unscale_(opt_G); nn.utils.clip_grad_norm_(G.parameters(), clip_norm)
            scaler.step(opt_G)
            scaler.update()

            running['D'] += loss_D.item()
            running['G_gan'] += loss_G_gan.item()
            running['G_l1'] += loss_G_l1.item()
            running['G_edge'] += loss_G_edge.item()
            global_step += 1

            if global_step % config['logging']['log_freq'] == 0:
                log_dict = {
                    'train/loss_D': loss_D.item(),
                    'train/loss_G_gan': loss_G_gan.item(),
                    'train/loss_G_l1': loss_G_l1.item(),
                    'train/loss_G_edge': loss_G_edge.item(),
                    'train/lr': sched_G.get_last_lr()[0],
                }
                for k, v in log_dict.items():
                    writer.add_scalar(k, v, global_step)
                if use_wandb:
                    log_dict['step'] = global_step
                    wandb.log(log_dict)

            if global_step % config['logging']['sample_freq'] == 0:
                save_samples(writer, x, y, fake, alpha, global_step,
                             config['logging']['num_samples'],
                             wandb_mod=wandb if use_wandb else None, epoch=epoch)

        sched_G.step(); sched_D.step()
        nb = max(1, len(train_loader))
        print(f"Epoch {epoch:03d} | D {running['D']/nb:.3f} | G_gan {running['G_gan']/nb:.3f} "
              f"| G_l1 {running['G_l1']/nb:.3f} | G_edge {running['G_edge']/nb:.3f}")
        if use_wandb:
            wandb.log({'epoch/loss_D': running['D']/nb, 'epoch/loss_G_gan': running['G_gan']/nb,
                       'epoch/loss_G_l1': running['G_l1']/nb, 'epoch/loss_G_edge': running['G_edge']/nb,
                       'epoch': epoch})

        # ---- Validacion ----
        val_l1 = validate(G, val_loader, device, comp_cfg)
        if val_l1 is not None:
            writer.add_scalar('val/masked_l1', val_l1, epoch)
            print(f"           val masked_L1: {val_l1:.4f}")
            if use_wandb:
                wandb.log({'val/masked_l1': val_l1, 'epoch': epoch})

        # ---- Checkpoints ----
        ckpt = {'epoch': epoch, 'global_step': global_step, 'best_val': best_val,
                'G': G.state_dict(), 'D': D.state_dict(),
                'opt_G': opt_G.state_dict(), 'opt_D': opt_D.state_dict(),
                'config': config}
        torch.save(ckpt, ck_dir / 'latest.pt')
        if val_l1 is not None and val_l1 < best_val:
            best_val = val_l1; ckpt['best_val'] = best_val
            torch.save(ckpt, ck_dir / 'best.pt')
            print(f"           [best] guardado (val_L1={best_val:.4f})")
        if (epoch + 1) % config['checkpoint']['save_freq'] == 0:
            torch.save(ckpt, ck_dir / f'epoch_{epoch:03d}.pt')

    writer.close()
    if use_wandb:
        wandb.finish()
    print(f"[Stage 2] Entrenamiento completo. Mejor checkpoint: {ck_dir / 'best.pt'}")


if __name__ == '__main__':
    main()
