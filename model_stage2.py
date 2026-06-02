"""
Stage 2 Pix2Pix architecture for LOCAL clip refinement.

Generator : U-Net (input = RGB + mask = 4ch, output = 3ch RGB)
Discriminator : conditional PatchGAN (70x70)
Loss : LSGAN/vanilla GAN + masked L1 + masked edge (geometry-preserving)

KEY DESIGN (restriccion innegociable):
    El clip NO se puede mover. Se garantiza por composicion dura:
        out = alpha * G(x, mask) + (1 - alpha) * base
    'alpha' se deriva de la mascara binaria del clip (dilatada + difuminada),
    asi que fuera de la region del clip la salida es identica al 'base' y la
    posicion/silueta del clip queda anclada por la mascara, no por la red.
"""

import math
import functools
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Weight init (pix2pix standard)
# ============================================================================
def init_weights(net: nn.Module, init_gain: float = 0.02) -> nn.Module:
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and ('Conv' in classname or 'Linear' in classname):
            nn.init.normal_(m.weight.data, 0.0, init_gain)
            if getattr(m, 'bias', None) is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif 'BatchNorm2d' in classname:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)
    net.apply(init_func)
    return net


def get_norm_layer(norm_type: str = 'instance'):
    if norm_type == 'instance':
        return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'batch':
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")


# ============================================================================
# U-Net generator (canonical pix2pix)
# ============================================================================
class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None,
                 outermost=False, innermost=False, norm_layer=nn.InstanceNorm2d,
                 use_dropout=False):
        super().__init__()
        self.outermost = outermost
        use_bias = (norm_layer == nn.InstanceNorm2d) or \
                   (isinstance(norm_layer, functools.partial) and norm_layer.func == nn.InstanceNorm2d)
        if input_nc is None:
            input_nc = outer_nc

        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                up = up + [nn.Dropout(0.5)]
            model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], 1)


class UnetGenerator(nn.Module):
    """
    U-Net. num_downs = log2(image_size). For 256 -> 8, for 512 -> 9.
    input_nc = 4 (RGB + mask), output_nc = 3.
    """
    def __init__(self, input_nc=4, output_nc=3, num_downs=8, ngf=64,
                 norm_layer=nn.InstanceNorm2d, use_dropout=True):
        super().__init__()
        unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=None,
                                             norm_layer=norm_layer, innermost=True)
        for _ in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=unet_block,
                                                 norm_layer=norm_layer, use_dropout=use_dropout)
        unet_block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=unet_block,
                                             outermost=True, norm_layer=norm_layer)

    def forward(self, x):
        return self.model(x)


# ============================================================================
# PatchGAN discriminator (conditional: sees [cond, image])
# ============================================================================
class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc=6, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        use_bias = (norm_layer == nn.InstanceNorm2d) or \
                   (isinstance(norm_layer, functools.partial) and norm_layer.func == nn.InstanceNorm2d)
        kw, padw = 4, 1
        sequence = [nn.Conv2d(input_nc, ndf, kw, 2, padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, 2, padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, 1, padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]
        sequence += [nn.Conv2d(ndf * nf_mult, 1, kw, 1, padw)]
        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)


# ============================================================================
# GAN loss
# ============================================================================
class GANLoss(nn.Module):
    def __init__(self, gan_mode='lsgan', target_real=1.0, target_fake=0.0):
        super().__init__()
        self.register_buffer('real_label', torch.tensor(target_real))
        self.register_buffer('fake_label', torch.tensor(target_fake))
        self.gan_mode = gan_mode
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unknown gan_mode: {gan_mode}")

    def _target(self, pred, target_is_real):
        t = self.real_label if target_is_real else self.fake_label
        return t.expand_as(pred).to(pred.device)

    def __call__(self, pred, target_is_real):
        return self.loss(pred, self._target(pred, target_is_real))


# ============================================================================
# Mask processing + composite + masked losses
# ============================================================================
def _gaussian_kernel(ksize: int, sigma: float, device, dtype) -> torch.Tensor:
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    k = torch.outer(g, g)
    return k.view(1, 1, ksize, ksize)


def make_soft_alpha(mask: torch.Tensor, dilate_px: int = 12, feather_px: int = 8) -> torch.Tensor:
    """
    Convierte la mascara binaria del clip (B,1,H,W in {0,1}) en un alpha suave:
      1) dilatacion -> incluye el 'entorno inmediato' del clip
      2) feather (gaussiano) -> borde suave para blending sin costuras
    El nucleo del clip se mantiene en 1.0, asi que la posicion queda anclada.
    """
    a = mask
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        a = F.max_pool2d(a, kernel_size=k, stride=1, padding=dilate_px)
    if feather_px > 0:
        ksize = 2 * feather_px + 1
        sigma = max(feather_px / 2.0, 0.5)
        kernel = _gaussian_kernel(ksize, sigma, a.device, a.dtype)
        a = F.conv2d(a, kernel, padding=feather_px)
        a = a.clamp(0.0, 1.0)
    return a


def composite(foreground: torch.Tensor, background: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """out = alpha * fg + (1 - alpha) * bg  (alpha broadcast sobre canales)."""
    return alpha * foreground + (1.0 - alpha) * background


def masked_l1(fake: torch.Tensor, target: torch.Tensor, alpha: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    diff = (fake - target).abs() * alpha
    denom = alpha.sum() * fake.size(1) + eps
    return diff.sum() / denom


def masked_edge_loss(fake: torch.Tensor, ref: torch.Tensor, alpha: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Preserva GEOMETRIA: hace coincidir los gradientes (bordes) de 'fake' con los
    de 'ref' (normalmente X) dentro de la region del clip. Bloquea la posicion del
    clip mientras se permite cambiar color/textura hacia el dominio realista.
    """
    fgx = fake[:, :, :, 1:] - fake[:, :, :, :-1]
    rgx = ref[:, :, :, 1:] - ref[:, :, :, :-1]
    ax = alpha[:, :, :, 1:]
    fgy = fake[:, :, 1:, :] - fake[:, :, :-1, :]
    rgy = ref[:, :, 1:, :] - ref[:, :, :-1, :]
    ay = alpha[:, :, 1:, :]
    lx = ((fgx - rgx).abs() * ax).sum() / (ax.sum() * fake.size(1) + eps)
    ly = ((fgy - rgy).abs() * ay).sum() / (ay.sum() * fake.size(1) + eps)
    return lx + ly


# ============================================================================
# Factories
# ============================================================================
def define_G(config: dict) -> nn.Module:
    m = config['model']
    image_size = config['dataset']['image_size']
    num_downs = int(round(math.log2(image_size)))
    norm_layer = get_norm_layer(m.get('norm', 'instance'))
    net = UnetGenerator(
        input_nc=m.get('g_input_nc', 4),       # RGB + mask
        output_nc=3,
        num_downs=num_downs,
        ngf=m.get('ngf', 64),
        norm_layer=norm_layer,
        use_dropout=m.get('use_dropout', True),
    )
    return init_weights(net, m.get('init_gain', 0.02))


def define_D(config: dict) -> nn.Module:
    m = config['model']
    norm_layer = get_norm_layer(m.get('norm', 'instance'))
    net = NLayerDiscriminator(
        input_nc=m.get('d_input_nc', 6),        # cond(X=3) + image(3)
        ndf=m.get('ndf', 64),
        n_layers=m.get('d_n_layers', 3),
        norm_layer=norm_layer,
    )
    return init_weights(net, m.get('init_gain', 0.02))


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
