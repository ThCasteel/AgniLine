"""ViT shared-encoder Siamese model `vitsiam`.

One Prithvi-EO-2.0 ViT encodes both dates with the same weights. The pretrained base is
frozen; LoRA adapters on the attention and MLP projections train with every new module. The
model maps (B, 2, 6, H, W) standardized bands (date 0 = pre, date 1 = post) to (B, 1, H, W)
logits on the same pixel grid, so `model.TwelveBand` and the export contract are unchanged.

- `BandRemap`: a fixed per-band affine from the pipeline standardization (one mean and SD
  per band in reflectance) to the normalization the ViT was pretrained with (DN = 10^4 x
  reflectance). Nodata (0 after standardization) becomes the pretrained value of the
  pipeline mean. No second normalization file.
- `PrithviViT`: patch embedding; one fixed position table, Prithvi's own bicubic resize of
  its 14 x 14 pretraining grid to the inference tile (512 px / 16 = 32 tokens); class token;
  pre-norm blocks with the timm/Prithvi key names; final LayerNorm on the last block. In
  training a crop (256 px = 16 tokens) takes a random window of the table, so training and
  inference use the same position vectors and every position stays inside the pretrained
  range (a direct sin-cos evaluation would give positions 16-31, which neither pretraining
  nor training sees). The table is saved with every checkpoint.
- `ViTSiam`: taps of the shared encoder -> pyramid neck (strides 4, 8, 16, 32) -> shared
  channel mask on the deepest levels -> fusion of [pre, post, |post - pre|] per level ->
  U-Net decoder of smp blocks; an optional conv branch adds skips at strides 1, 2 and 4.
- `share_frozen_base`: makes fold models use one base object, so that an ensemble graph
  stores the base once.
- Fuel head (run R12): `model.FuelHead` on the four neck outputs of each date, after the
  shared channel mask. Training only: it does not feed the decoder and is not built for export.

Rasters are tiles of the fire UTM grid (EPSG:326zz) with 30 m pixels. The model keeps the
grid and uses no distances or areas; one token covers patch_px x patch_px pixels (16 x 30 m =
480 m). Every sized or tuned value comes from `configs/train_v1.yaml` (section `model.vit`,
and `selection.tile_px` for the position table). Fixed structure of the arm, as the ResNet-34
stages are for the CNN arms: the strides and kernels of the neck (1 x 1 reduce, 2 x 2
transposed convs, 2 x 2 max-pool), of the branch (3 x 3, stride 2 between levels) and of the
head (3 x 3); the sin-cos formula of the pretrained model.
"""

import functools
import hashlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoderBlock
from segmentation_models_pytorch.encoders import get_encoder
from torch import Tensor, nn

from burnmap.config import Config
from burnmap.train.model import (
    FuelHead,
    SharedChannelDropout,
    fuel_head_settings,
    fuel_logits_per_date,
)

LORA_TARGETS = ("qkv", "proj", "fc1", "fc2")
# The U-Net wiring below (neck strides 4-32, decoder strides 16-1, branch strides 1-4) is
# built for a 16 px patch grid with four taps.
NECK_LEVELS = 4
NECK_PATCH_PX = 16
BRANCH_LEVELS = 3
MAX_STRIDE = 2 * NECK_PATCH_PX
DECODER_STRIDES = (16, 8, 4, 2, 1)
# Run R11f: the CNN change path gives one fused map per ResNet level at these strides.
# The ResNet stops at stride 16: its stride-32 stage holds most of its weights and the ViT
# gives the coarse context.
CNN_STRIDES = (2, 4, 8, 16)
CNN_DEPTH = len(CNN_STRIDES)
# The CNN arms' encoder has 5 levels (strides 2-32); the shared channel mask acts on its deepest
# `model.dropout.siamese.levels` levels. The CNN path masks the levels it has of those.
CNN_ARM_DEPTH = 5
# The burn-index channels, in this order, then the valid mask. Definitions in BurnIndices.
INDEX_NAMES = ("dnbr", "rbr", "dndvi")
INDEX_BANDS = ("red", "nir", "swir22")
# Strides at which the decoder gets the index channels (stride 1 as computed, 2 and 4 as the
# masked mean of each window).
INDEX_STRIDES = (1, 2, 4)
CHECKPOINT_PREFIX = "encoder."
# Checkpoint keys that the single-frame encoder does not use: the position buffer of the
# pretraining grid (required, checked against the formula, then recomputed) and the
# time/location encoders of the TL models.
_POSITION_KEY = "pos_embed"
_DROPPED_PREFIXES = ("temporal_embed_enc.", "location_embed_enc.")
# Encoder state derived from the config, not from the pretrained file.
_DERIVED_KEYS = ("pos_table",)
# Check tolerance, not a model value: float32 rounding of a stored position buffer against
# the float64 formula (measured on Prithvi-EO-2.0 tiny-TL: max 5.8e-7). Larger differences
# mean another position scheme.
_POSITION_ATOL = 1e-5


def sincos_1d(dim: int, positions: np.ndarray) -> np.ndarray:
    """MAE 1-D sin-cos embedding of positions (M,) -> (M, dim), float64; sin half first."""
    if dim % 2:
        raise ValueError(f"sin-cos embedding needs an even dimension, got {dim}")
    omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
    omega = 1.0 / 10000.0**omega
    angles = np.outer(np.asarray(positions, dtype=np.float64).reshape(-1), omega)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


@functools.lru_cache(maxsize=16)
def _grid_table(dim: int, rows: int, cols: int) -> np.ndarray:
    """Read-only float32 table of `grid_position_embedding` (numpy, so that a tensor made
    while torch.export traces the model is never cached)."""
    if dim % 16:
        raise ValueError(f"the 3-D sin-cos split needs dim divisible by 16, got {dim}")
    w_dim = h_dim = dim // 16 * 6
    t_dim = dim // 16 * 4
    along_w = np.tile(sincos_1d(w_dim, np.arange(cols)), (rows, 1))
    along_h = np.repeat(sincos_1d(h_dim, np.arange(rows)), cols, axis=0)
    along_t = np.repeat(sincos_1d(t_dim, np.zeros(1)), rows * cols, axis=0)
    table = np.concatenate([along_w, along_h, along_t], axis=1).astype(np.float32)
    table.flags.writeable = False
    return table


def grid_position_embedding(dim: int, rows: int, cols: int) -> Tensor:
    """Prithvi-EO-2.0 3-D sin-cos positions for one frame (t = 0) on a rows x cols token grid.

    Same formula as Prithvi's `get_3d_sincos_pos_embed`: the embedding is split
    w : h : t = 6 : 6 : 4 sixteenths of `dim`, in that order, and tokens run row by row
    (column index fastest), with integer token positions. On the 14 x 14 pretraining grid it
    equals the checkpoint's stored buffer (frame 0). Returns a new float32 CPU tensor
    (rows * cols, dim); the class-token row (zeros) is not included.
    """
    return torch.from_numpy(_grid_table(int(dim), int(rows), int(cols)).copy())


def position_table(dim: int, pretrain_grid: int, grid: int) -> Tensor:
    """Fixed position table (grid, grid, dim), float32, as Prithvi's `_interpolate_pos_encoding`.

    The sin-cos grid of the pretraining image (pretrain_grid x pretrain_grid tokens, t = 0) is
    resized bicubically with align_corners=True to grid x grid; the pretraining size is
    returned unchanged. Every position stays inside the pretrained range 0 .. pretrain_grid - 1;
    one token step is (pretrain_grid - 1) / (grid - 1) pretrained steps.
    """
    pretrain_grid, grid = int(pretrain_grid), int(grid)
    if pretrain_grid < 2 or grid < 2:
        raise ValueError(f"position grids need at least 2 tokens, got {pretrain_grid} and {grid}")
    base = grid_position_embedding(dim, pretrain_grid, pretrain_grid)
    if grid == pretrain_grid:
        return base.reshape(grid, grid, dim)
    image = base.double().reshape(1, pretrain_grid, pretrain_grid, dim).permute(0, 3, 1, 2)
    resized = F.interpolate(image, size=(grid, grid), mode="bicubic", align_corners=True)
    return resized[0].permute(1, 2, 0).float().contiguous()


class LoRA(nn.Module):
    """Low-rank update scale * up(down(x)) beside a frozen linear layer; scale = alpha / rank.

    `down` keeps the nn.Linear default initialisation (Kaiming uniform, a = sqrt 5) and `up`
    starts at zero, so the wrapped layer starts as the pretrained one.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float) -> None:
        super().__init__()
        rank = int(rank)
        if rank < 1:
            raise ValueError(f"LoRA rank must be at least 1, got {rank}")
        self.down = nn.Linear(int(in_features), rank, bias=False)
        self.up = nn.Linear(rank, int(out_features), bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = float(alpha) / rank

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.down(x)) * self.scale

    def extra_repr(self) -> str:
        return f"scale={self.scale}"


def _lora(
    target: str, targets: Sequence[str], c_in: int, c_out: int, rank: int, alpha: float
) -> LoRA | None:
    return LoRA(c_in, c_out, rank, alpha) if int(rank) > 0 and target in targets else None


class Attention(nn.Module):
    """Multi-head self-attention with the timm/Prithvi key names `qkv` and `proj`.

    Softmax attention is written out (no fused kernel), so every backend runs the same
    arithmetic and the ONNX graph holds plain MatMul and Softmax. `qkv_lora` and `proj_lora`
    are optional LoRA updates.
    """

    def __init__(
        self, dim: int, heads: int, lora_rank: int, lora_alpha: float, lora_targets: Sequence[str]
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.heads = int(heads)
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qkv_lora = _lora("qkv", lora_targets, dim, 3 * dim, lora_rank, lora_alpha)
        self.proj_lora = _lora("proj", lora_targets, dim, dim, lora_rank, lora_alpha)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x)
        if self.qkv_lora is not None:
            qkv = qkv + self.qkv_lora(x)
        q, k, v = qkv.reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        mixed = (weights @ v).transpose(1, 2).reshape(b, n, d)
        out = self.proj(mixed)
        if self.proj_lora is not None:
            out = out + self.proj_lora(mixed)
        return out


class Mlp(nn.Module):
    """timm `Mlp`: fc1, exact (erf) GELU, fc2; optional LoRA updates `fc1_lora`, `fc2_lora`."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        lora_rank: int,
        lora_alpha: float,
        lora_targets: Sequence[str],
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.fc1_lora = _lora("fc1", lora_targets, dim, hidden, lora_rank, lora_alpha)
        self.fc2_lora = _lora("fc2", lora_targets, hidden, dim, lora_rank, lora_alpha)

    def forward(self, x: Tensor) -> Tensor:
        h = self.fc1(x)
        if self.fc1_lora is not None:
            h = h + self.fc1_lora(x)
        h = self.act(h)
        out = self.fc2(h)
        if self.fc2_lora is not None:
            out = out + self.fc2_lora(h)
        return out


class CanonMixer(nn.Module):
    """Canon-style token mixer (arm R11c): a residual depthwise 3 x 3 convolution
    over the token grid, zero-initialised so that it starts as the identity. The class token
    passes unchanged; the grid is zero-padded at the tile edge."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        # The layer starts at zero. Building it inside a forked CPU generator draws nothing
        # from the seeded stream, so every other module starts as it does without the mixer.
        with torch.random.fork_rng(devices=[]):
            self.conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: Tensor, rows: int, cols: int) -> Tensor:
        cls, tokens = x[:, :1], x[:, 1:]
        b, n, d = tokens.shape
        grid = tokens.transpose(1, 2).reshape(b, d, rows, cols)
        mixed = self.conv(grid).flatten(2).transpose(1, 2)
        return torch.cat([cls, tokens + mixed], dim=1)


class Block(nn.Module):
    """Pre-norm transformer block with the timm/Prithvi key names; optional Canon mixer
    after the attention residual."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float,
        eps: float,
        lora_rank: int,
        lora_alpha: float,
        lora_targets: Sequence[str],
        canon: bool,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, heads, lora_rank, lora_alpha, lora_targets)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), lora_rank, lora_alpha, lora_targets)
        self.canon = CanonMixer(dim) if canon else None

    def forward(self, x: Tensor, rows: int, cols: int) -> Tensor:
        x = x + self.attn(self.norm1(x))
        if self.canon is not None:
            x = self.canon(x, rows, cols)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    """Non-overlapping patch_px x patch_px convolution; key `proj` as in the checkpoint."""

    def __init__(self, in_channels: int, dim: int, patch_px: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_px, stride=patch_px)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class PrithviViT(nn.Module):
    """Prithvi-EO-2.0 ViT encoder for single-date images.

    Input (n, C, H, W) in the pretrained normalization, H and W multiples of patch_px and at
    most table_grid tokens per side. Returns one map (n, dim, H / patch_px, W / patch_px) per
    tap; `taps` are 1-based block numbers in increasing order. The final LayerNorm is applied
    to the output of the last block only, as in Prithvi's `forward_features`; blocks after
    the last tap are not run. Positions come from `pos_table` (`position_table` from the
    pretraining grid to table_grid), a persistent buffer: a checkpoint carries the table it
    trained with, and a strict load into a model with another table size fails. The
    state-dict keys of the pretrained base are the checkpoint's `encoder.*` keys without the
    prefix, except `pos_embed` and the time/location encoders.
    """

    def __init__(
        self,
        in_channels: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_ratio: float,
        patch_px: int,
        eps: float,
        taps: Sequence[int],
        lora_rank: int,
        lora_alpha: float,
        lora_targets: Sequence[str],
        canon_blocks: int,
        pretrain_grid: int,
        table_grid: int,
    ) -> None:
        super().__init__()
        self.dim, self.depth, self.patch_px = int(dim), int(depth), int(patch_px)
        taps = tuple(int(t) for t in taps)
        if not taps or list(taps) != sorted(set(taps)) or taps[0] < 1 or taps[-1] > self.depth:
            raise ValueError(f"taps must be increasing block numbers in 1..{self.depth}: {taps}")
        canon_blocks = int(canon_blocks)
        if not 0 <= canon_blocks <= self.depth:
            raise ValueError(f"canon_blocks must be in [0, {self.depth}], got {canon_blocks}")
        targets = [str(t) for t in lora_targets]
        unknown = sorted(set(targets) - set(LORA_TARGETS))
        if unknown:
            raise ValueError(f"unknown LoRA targets {unknown}; use some of {list(LORA_TARGETS)}")
        self.taps = taps
        self.pretrain_grid = int(pretrain_grid)
        self.patch_embed = PatchEmbed(in_channels, self.dim, self.patch_px)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.blocks = nn.ModuleList(
            Block(dim, heads, mlp_ratio, eps, lora_rank, lora_alpha, targets, i < canon_blocks)
            for i in range(self.depth)
        )
        self.norm = nn.LayerNorm(self.dim, eps=eps)
        self.register_buffer("pos_table", position_table(self.dim, self.pretrain_grid, table_grid))

    def positions(self, n: int, rows: int, cols: int, offsets: Tensor | None) -> Tensor:
        """Position vectors of a rows x cols token grid: the table window at `offsets`.

        offsets: (n, 2) integer window origins (row, col) in tokens, one per image; None
        takes the window at (0, 0) for every image and returns (rows * cols, dim), shared by
        the batch. Otherwise returns (n, rows * cols, dim).
        """
        grid = self.pos_table.shape[0]
        if rows > grid or cols > grid:
            raise ValueError(f"{rows} x {cols} tokens exceed the {grid} x {grid} position table")
        if offsets is None:
            return self.pos_table[:rows, :cols].reshape(rows * cols, self.dim)
        if tuple(offsets.shape) != (n, 2):
            raise ValueError(f"offsets must have shape ({n}, 2), got {tuple(offsets.shape)}")
        offsets = offsets.to(device=self.pos_table.device, dtype=torch.long)
        if bool((offsets < 0).any()) or bool(
            (offsets + torch.tensor([rows, cols]).to(offsets) > grid).any()
        ):
            raise ValueError("a position window extends beyond the table")
        r = offsets[:, :1] + torch.arange(rows, device=offsets.device)
        c = offsets[:, 1:] + torch.arange(cols, device=offsets.device)
        return self.pos_table[r[:, :, None], c[:, None, :]].reshape(n, rows * cols, self.dim)

    def forward(self, x: Tensor, offsets: Tensor | None = None) -> list[Tensor]:
        n, _, height, width = x.shape
        if height % self.patch_px or width % self.patch_px:
            raise ValueError(f"H and W must be multiples of {self.patch_px}: {height} x {width}")
        rows, cols = height // self.patch_px, width // self.patch_px
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        # The positions stay float32, as Prithvi's float32 buffer does under autocast.
        tokens = tokens + self.positions(n, rows, cols, offsets)
        cls = self.cls_token.expand(n, -1, -1).to(tokens.dtype)  # the class position is zero
        seq = torch.cat([cls, tokens], dim=1)
        maps: list[Tensor] = []
        for number, block in enumerate(self.blocks, start=1):
            seq = block(seq, rows, cols)
            if number in self.taps:
                out = self.norm(seq) if number == self.depth else seq
                maps.append(out[:, 1:].transpose(1, 2).reshape(n, self.dim, rows, cols))
            if number == self.taps[-1]:
                break
        return maps


def _conv_bn_relu(c_in: int, c_out: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def _up2(channels: int) -> list[nn.Module]:
    return [
        nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    ]


class PyramidNeck(nn.Module):
    """Four stride-16 ViT taps -> feature maps at strides 4, 8, 16 and 32.

    Each tap: 1 x 1 conv dim -> channels with BN and ReLU, then two 2 x 2 transposed convs
    (stride 4), one (stride 8), identity (stride 16) or a 2 x 2 max-pool (stride 32).
    """

    def __init__(self, dim: int, channels: int) -> None:
        super().__init__()
        self.reduce = nn.ModuleList(_conv_bn_relu(dim, channels, 1) for _ in range(NECK_LEVELS))
        self.rescale = nn.ModuleList(
            [
                nn.Sequential(*_up2(channels), *_up2(channels)),
                nn.Sequential(*_up2(channels)),
                nn.Identity(),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ]
        )

    def forward(self, taps: Sequence[Tensor]) -> list[Tensor]:
        if len(taps) != NECK_LEVELS:
            raise ValueError(f"the neck takes {NECK_LEVELS} taps, got {len(taps)}")
        return [
            rescale(reduce(tap))
            for reduce, rescale, tap in zip(self.reduce, self.rescale, taps, strict=True)
        ]


class DetailBranch(nn.Module):
    """Convolution branch for boundary detail (one token is 480 m wide), shared by the dates.

    Stride 1: two conv 3 x 3 (in -> c1 -> c1); stride 2: conv 3 x 3 stride 2 (c1 -> c2);
    stride 4: conv 3 x 3 stride 2 (c2 -> c4); each with BN and ReLU. Takes the pipeline's
    standardized bands, not the remapped ones, of both dates in one batch.
    """

    def __init__(self, in_channels: int, channels: Sequence[int]) -> None:
        super().__init__()
        if len(channels) != BRANCH_LEVELS:
            raise ValueError(f"branch_channels needs {BRANCH_LEVELS} values, got {list(channels)}")
        c1, c2, c4 = (int(c) for c in channels)
        self.s1 = nn.Sequential(_conv_bn_relu(in_channels, c1, 3), _conv_bn_relu(c1, c1, 3))
        self.s2 = _conv_bn_relu(c1, c2, 3, stride=2)
        self.s4 = _conv_bn_relu(c2, c4, 3, stride=2)

    def forward(self, x: Tensor) -> list[Tensor]:
        f1 = self.s1(x)
        f2 = self.s2(f1)
        return [f1, f2, self.s4(f2)]


class Fuse(nn.Module):
    """Fusion of one level: 1 x 1 conv with BN and ReLU on [pre, post, |post - pre|]."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = _conv_bn_relu(3 * channels, channels, 1)

    def forward(self, pre: Tensor, post: Tensor) -> Tensor:
        return self.net(torch.cat([pre, post, (post - pre).abs()], dim=1))


class SignedFuse(nn.Module):
    """Fusion of one CNN-path level: 1 x 1 conv with BN and ReLU on [pre, post, post - pre].

    The sign of the change is kept (R11's `Fuse` takes the absolute difference)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = _conv_bn_relu(3 * in_channels, out_channels, 1)

    def forward(self, pre: Tensor, post: Tensor) -> Tensor:
        return self.net(torch.cat([pre, post, post - pre], dim=1))


class CnnChangePath(nn.Module):
    """Siamese ResNet change path of run R11f, shared by the dates.

    The smp encoder of the CNN arms (R2 uses the same `resnet34`), cut after stride 16, reads
    the pipeline's standardized bands of both dates as one batch of 2B ([pre; post]). Its
    levels at strides 2, 4, 8 and 16 take the shared channel mask where R2 takes it (the
    deepest `dropout_levels` of R2's 5 levels: here stride 16 for 2 levels), then one
    `SignedFuse` each. Returns the 4 fused maps, shallow to deep. `weights` is the smp weight
    name ("imagenet") or None for random weights.
    """

    def __init__(
        self,
        encoder: str,
        weights: str | None,
        in_channels: int,
        fuse_channels: Sequence[int],
        dropout_p: float,
        dropout_levels: int,
    ) -> None:
        super().__init__()
        fuse_channels = [int(c) for c in fuse_channels]
        if len(fuse_channels) != CNN_DEPTH:
            raise ValueError(f"cnn_path.fuse_channels needs {CNN_DEPTH} values: {fuse_channels}")
        if not 0 <= int(dropout_levels) <= CNN_ARM_DEPTH:
            raise ValueError(f"dropout levels must be in [0, {CNN_ARM_DEPTH}]: {dropout_levels}")
        if not str(encoder).startswith("resnet"):
            raise ValueError(f"cnn_path.encoder must be an smp ResNet, got {encoder!r}")
        self.encoder = get_encoder(
            encoder, in_channels=in_channels, depth=CNN_DEPTH, weights=weights
        )
        # smp keeps the unused stride-32 stage; drop it (no dead weights in checkpoints).
        del self.encoder.layer4
        levels = list(self.encoder.out_channels)[1:]  # level 0 is the input itself
        self.first_masked = CNN_ARM_DEPTH - int(dropout_levels)
        self.feature_dropout = nn.ModuleList(
            SharedChannelDropout(dropout_p) for _ in range(self.first_masked, CNN_DEPTH)
        )
        self.fuse = nn.ModuleList(
            SignedFuse(c_in, c_out) for c_in, c_out in zip(levels, fuse_channels, strict=True)
        )
        self.out_channels = fuse_channels

    def forward(self, both: Tensor, b: int) -> list[Tensor]:
        features = self.encoder(both)[1:]
        pre = [f[:b] for f in features]
        post = [f[b:] for f in features]
        for j, drop in enumerate(self.feature_dropout):
            i = self.first_masked + j
            pre[i], post[i] = drop(pre[i], post[i])
        return [fuse(p, q) for fuse, p, q in zip(self.fuse, pre, post, strict=True)]


class BurnIndices(nn.Module):
    """Fixed burn-index channels of run R11f, computed in the graph; nothing trains.

    Input: the pipeline's standardized bands of each date (B, 6, H, W). Reflectance
    (unitless) is rho = mean + sd * z with the pipeline statistics. Per date:
    NBR = (nir - swir22) / max(nir + swir22, eps) and NDVI = (nir - red) / max(nir + red, eps),
    each clipped to [-1, 1]. Output (B, 4, H, W): dNBR = NBR_pre - NBR_post,
    RBR = dNBR / max(NBR_pre + rbr_offset, rbr_min_denominator) (the floor acts only where
    NBR_pre is near -1, water or deep shadow, and keeps float error from growing there),
    dNDVI = NDVI_pre - NDVI_post, each clipped to
    [-clip, clip] and set to 0 where a date is nodata; then the valid mask (1 where both dates
    have data). A date is nodata where all its standardized bands are exactly 0 (the pipeline,
    the export contract and the ENVI preprocessor fill nodata so). Every operation is
    continuous in the input except the nodata test, so ONNX Runtime and torch agree.
    """

    def __init__(
        self,
        mean: Sequence[float],
        sd: Sequence[float],
        bands: Mapping[str, int],
        eps: float,
        rbr_offset: float,
        rbr_min_denominator: float,
        clip: float,
    ) -> None:
        super().__init__()
        if len(mean) != len(sd):
            raise ValueError("mean and sd need one value per band")
        missing = sorted(set(INDEX_BANDS) - set(bands))
        if missing:
            raise ValueError(f"cnn_path.index_bands lacks {missing}")
        positions = [int(bands[name]) for name in INDEX_BANDS]
        if any(not 0 <= i < len(mean) for i in positions) or len(set(positions)) != 3:
            raise ValueError(f"cnn_path.index_bands must be 3 distinct band positions: {bands}")
        if not (float(eps) > 0 and float(rbr_offset) > 1 and float(clip) > 0):
            raise ValueError("cnn_path needs index_eps > 0, rbr_offset > 1 and index_clip > 0")
        if not 0 < float(rbr_min_denominator) < float(rbr_offset):
            raise ValueError("cnn_path.rbr_min_denominator must be in (0, rbr_offset)")
        self.red, self.nir, self.swir22 = positions
        self.eps, self.rbr_offset, self.clip = float(eps), float(rbr_offset), float(clip)
        self.rbr_min = float(rbr_min_denominator)
        shape = (1, -1, 1, 1)
        self.register_buffer("mean", torch.tensor([float(v) for v in mean]).view(shape))
        self.register_buffer("sd", torch.tensor([float(v) for v in sd]).view(shape))

    def _ratio(self, rho: Tensor, a: int, b: int) -> Tensor:
        top, bottom = rho[:, a : a + 1], rho[:, b : b + 1]
        return ((top - bottom) / torch.clamp(top + bottom, min=self.eps)).clamp(-1.0, 1.0)

    def forward(self, pre: Tensor, post: Tensor) -> Tensor:
        valid = (pre.abs().sum(dim=1, keepdim=True) > 0) & (post.abs().sum(dim=1, keepdim=True) > 0)
        rho_pre = self.mean + self.sd * pre
        rho_post = self.mean + self.sd * post
        nbr_pre = self._ratio(rho_pre, self.nir, self.swir22)
        nbr_post = self._ratio(rho_post, self.nir, self.swir22)
        dnbr = nbr_pre - nbr_post
        rbr = dnbr / torch.clamp(nbr_pre + self.rbr_offset, min=self.rbr_min)
        dndvi = self._ratio(rho_pre, self.nir, self.red) - self._ratio(rho_post, self.nir, self.red)
        mask = valid.to(pre.dtype)
        indices = torch.cat([dnbr, rbr, dndvi], dim=1).clamp(-self.clip, self.clip) * mask
        return torch.cat([indices, mask], dim=1)


def pool_indices(indices: Tensor, stride: int) -> Tensor:
    """`BurnIndices` output at a coarser stride: the mean of each index over the valid pixels
    of each stride x stride window (0 when none is valid), then the valid fraction."""
    if stride == 1:
        return indices
    values, mask = indices[:, :-1], indices[:, -1:]
    share = F.avg_pool2d(mask, stride)
    mean = F.avg_pool2d(values, stride) / torch.clamp(share, min=1e-6)  # values are 0 where invalid
    return torch.cat([mean, share], dim=1)


class CnnHead(nn.Module):
    """Burn logits of the CNN change path of run R11f, part of the exported model.

    A small FPN on the fused CNN levels (strides 2 to 16; the stride-2 level may carry the
    burn-index channels): a 1 x 1 lateral conv to `channels` per level, top-down nearest
    upsampling and addition, a 3 x 3 conv with BN and ReLU, a 1 x 1 classifier at stride 2,
    then bilinear upsampling to the input grid. The model output is the decoder logits plus
    these logits, so the CNN path always contributes; in training these logits also take their
    own loss (`cnn_path.aux_weight`), so the path must detect burn without the ViT.
    """

    def __init__(self, in_channels: Sequence[int], channels: int, classes: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(int(c), channels, 1) for c in in_channels)
        self.smooth = _conv_bn_relu(channels, channels, 3)
        self.classify = nn.Conv2d(channels, classes, 1)

    def forward(self, levels: Sequence[Tensor], size: tuple[int, int]) -> Tensor:
        y = self.lateral[-1](levels[-1])
        for lateral, level in zip(self.lateral[-2::-1], levels[-2::-1], strict=True):
            y = F.interpolate(y, size=level.shape[-2:], mode="nearest") + lateral(level)
        y = self.classify(self.smooth(y))
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)


def _cat(*maps: Tensor | None) -> Tensor | None:
    present = [m for m in maps if m is not None]
    return torch.cat(present, dim=1) if present else None


class BandRemap(nn.Module):
    """Fixed per-band affine from the pipeline standardization to the pretrained one.

    z_pre = (dn_per_unit * (mean + sd * z) - pre_mean) / pre_sd, where mean and sd are the
    pipeline statistics in reflectance (unitless; every mean and SD below 1) and pre_mean and
    pre_sd the pretraining statistics in DN (dn_per_unit DN = reflectance 1). Persistent
    buffers, not trained.
    """

    def __init__(
        self,
        mean: Sequence[float],
        sd: Sequence[float],
        pre_mean: Sequence[float],
        pre_sd: Sequence[float],
        dn_per_unit: float,
    ) -> None:
        super().__init__()
        values = [np.asarray(v, dtype=np.float64) for v in (mean, sd, pre_mean, pre_sd)]
        mean_, sd_, pre_mean_, pre_sd_ = values
        if len({v.shape for v in values}) != 1 or mean_.ndim != 1:
            raise ValueError("mean, sd, pre_mean and pre_sd must be 1-D with one value per band")
        if not all(np.all(np.isfinite(v)) for v in values):
            raise ValueError("normalization statistics must be finite")
        if not (np.all(sd_ > 0) and np.all(pre_sd_ > 0) and float(dn_per_unit) > 0):
            raise ValueError("standard deviations and dn_per_unit must be positive")
        if np.any(np.abs(mean_) >= 1.0) or np.any(sd_ >= 1.0):
            raise ValueError(
                "pipeline mean and sd must be reflectance (below 1); these look like DN"
            )
        scale = float(dn_per_unit) * sd_ / pre_sd_
        shift = (float(dn_per_unit) * mean_ - pre_mean_) / pre_sd_
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("shift", torch.tensor(shift, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, z: Tensor) -> Tensor:
        return z * self.scale + self.shift


class ViTSiam(nn.Module):
    """Siamese change model with one shared, frozen ViT encoder and LoRA.

    Input (B, 2, C, H, W), H and W multiples of 32; x[:, 0] is pre, x[:, 1] is post. Both
    dates run through the remap, the encoder, the neck and the branch as one batch of 2B
    ([pre; post]), so every BatchNorm sees both dates together; the halves are split only at
    the shared channel mask and the fusion. In training each pair takes one random window of the
    position table (the same for both dates), drawn from the seeded torch generator; in eval
    every image takes the window at (0, 0), the whole table for a 512 px tile. Output
    (B, classes, H, W) logits on the input grid.

    `fuel` (`model.fuel_head_settings`, or None) adds the training-only fuel head on the
    deepest `aux.fuel.levels` neck outputs (4: all four), after the shared channel mask.
    With the head, training mode returns (logits, fuel_logits); eval mode, and a model
    without the head, return the logits only.
    The head does not feed the decoder and is not built for export.

    `cnn` (run R11f; `model.vit.cnn_path`, or None for R11) adds a Siamese ResNet change
    path (`CnnChangePath`): its fused levels at strides 16, 8, 4 and 2 join the decoder skips
    of the same stride. With `cnn.indices` the fixed `BurnIndices` channels join the decoder
    skips at strides 1, 2 and 4 and the stride-2 input of the CNN head. The output logits are
    the decoder logits plus the `CnnHead` logits (residual composition: the ViT decoder
    corrects the CNN map and cannot leave the CNN path out). With `cnn.aux_weight` > 0 the
    training mode returns (logits, cnn_logits) for the extra loss on the CNN head.
    `cnn_weights` loads the smp weights `cnn.weights` (a training build); otherwise the CNN
    encoder starts random (export). `index_stats` holds the pipeline `mean` and `sd`
    (reflectance) for the indices. The CNN-path modules are built last, so the encoder (LoRA),
    remap, neck and fusion start from R11's values; the decoder blocks change width, so they
    and the modules built after them (head, branch) start from other seeded values.

    With `overlap_kernel_px`, a shared, zero-initialized residual convolution acts on
    the remapped bands before the frozen patch projection. Its receptive field crosses
    patch boundaries. The update uses valid neighbors and applies only to valid pixels.
    With `post_only`, both slots receive the second image, including the detail branch.
    """

    def __init__(
        self,
        encoder: PrithviViT,
        remap: BandRemap,
        in_channels: int,
        neck_channels: int,
        branch_channels: Sequence[int],
        decoder_channels: Sequence[int],
        classes: int,
        dropout_p: float,
        dropout_levels: int,
        fuel: Mapping[str, int] | None = None,
        cnn: Mapping[str, Any] | None = None,
        cnn_weights: bool = False,
        index_stats: Mapping[str, Sequence[float]] | None = None,
        overlap_kernel_px: int | None = None,
        post_only: bool = False,
    ) -> None:
        super().__init__()
        if len(encoder.taps) != NECK_LEVELS or encoder.patch_px != NECK_PATCH_PX:
            raise ValueError(
                f"the neck needs {NECK_LEVELS} taps on a {NECK_PATCH_PX} px patch grid, got "
                f"{len(encoder.taps)} taps and patch_px {encoder.patch_px}"
            )
        decoder_channels = [int(c) for c in decoder_channels]
        if len(decoder_channels) != len(DECODER_STRIDES):
            raise ValueError(
                f"decoder_channels needs {len(DECODER_STRIDES)} values: {decoder_channels}"
            )
        dropout_levels = int(dropout_levels)
        if not 0 <= dropout_levels <= NECK_LEVELS:
            raise ValueError(f"dropout levels must be in [0, {NECK_LEVELS}], got {dropout_levels}")
        neck_channels = int(neck_channels)
        branch = [int(c) for c in branch_channels]
        if branch:
            skips = [neck_channels, neck_channels, neck_channels + branch[2], branch[1], branch[0]]
        else:
            skips = [neck_channels, neck_channels, neck_channels, 0, 0]
        cnn_fuse: list[int] = []
        index_channels = 0
        if cnn is not None:
            cnn_fuse = [int(c) for c in cnn["fuse_channels"]]
            if len(cnn_fuse) != CNN_DEPTH:
                raise ValueError(f"cnn_path.fuse_channels needs {CNN_DEPTH} values: {cnn_fuse}")
            indices = [str(i) for i in cnn["indices"]]
            if indices not in ([], list(INDEX_NAMES)):
                raise ValueError(f"cnn_path.indices must be [] or {list(INDEX_NAMES)}: {indices}")
            index_channels = len(indices) + 1 if indices else 0
            # Decoder skips are ordered by DECODER_STRIDES (16, 8, 4, 2, 1).
            skips = [s + c for s, c in zip(skips, [*cnn_fuse[::-1], 0], strict=True)]
            for slot in (2, 3, 4):  # strides 4, 2, 1 (INDEX_STRIDES)
                skips[slot] += index_channels
        self.encoder = encoder
        self.remap = remap
        self.post_only = post_only
        self.overlap: nn.Conv2d | None = None
        if overlap_kernel_px is not None:
            if (
                type(overlap_kernel_px) is not int
                or overlap_kernel_px < 3
                or overlap_kernel_px % 2 == 0
            ):
                raise ValueError("overlap_kernel_px must be an odd integer of at least 3 pixels")
            # Keep both the pretrained projection and the R11 initialization of every other layer.
            with torch.random.fork_rng(devices=[]):
                self.overlap = nn.Conv2d(
                    in_channels,
                    in_channels,
                    overlap_kernel_px,
                    padding=overlap_kernel_px // 2,
                    bias=False,
                )
            nn.init.zeros_(self.overlap.weight)
        self.neck = PyramidNeck(encoder.dim, neck_channels)
        self.dropout_levels = dropout_levels
        # Entry j acts on neck level (NECK_LEVELS - dropout_levels + j): shallow to deep.
        self.feature_dropout = nn.ModuleList(
            SharedChannelDropout(dropout_p) for _ in range(dropout_levels)
        )
        self.fuse = nn.ModuleList(Fuse(neck_channels) for _ in range(NECK_LEVELS))
        ins = [neck_channels, *decoder_channels[:-1]]
        self.decoder = nn.ModuleList(
            UnetDecoderBlock(
                c_in, c_skip, c_out, use_norm="batchnorm", interpolation_mode="nearest"
            )
            for c_in, c_skip, c_out in zip(ins, skips, decoder_channels, strict=True)
        )
        self.head = nn.Conv2d(decoder_channels[-1], int(classes), kernel_size=3, padding=1)
        # Built last: with or without the branch, the modules above draw the same initial
        # values from the seeded generator (decoder blocks whose skip width changes excepted).
        self.branch: DetailBranch | None = DetailBranch(in_channels, branch) if branch else None
        self.fuse_branch: nn.ModuleList | None = (
            nn.ModuleList(Fuse(c) for c in branch) if branch else None
        )
        # Run R12 only. Built after the branch: a model with the fuel head starts from
        # the values of the model without it.
        # The head reads the deepest `aux.fuel.levels` neck outputs (4: all of them).
        self.fuel_levels = 0 if fuel is None else int(fuel["levels"])
        if fuel is not None and not 1 <= self.fuel_levels <= NECK_LEVELS:
            raise ValueError(
                f"aux.fuel.levels={self.fuel_levels}: the neck has {NECK_LEVELS} levels"
            )
        self.fuel_head: FuelHead | None = (
            FuelHead(
                [neck_channels] * self.fuel_levels,
                int(fuel["head_channels"]),
                int(fuel["classes"]),
            )
            if fuel is not None
            else None
        )
        # Run R11f. Built last (see the class docstring).
        self.cnn_path: CnnChangePath | None = None
        self.indices: BurnIndices | None = None
        self.cnn_head: CnnHead | None = None
        self.cnn_aux = False
        if cnn is not None:
            self.cnn_path = CnnChangePath(
                str(cnn["encoder"]),
                str(cnn["weights"]) if cnn_weights else None,
                in_channels,
                cnn_fuse,
                dropout_p,
                dropout_levels,
            )
            if index_channels:
                if index_stats is None:
                    raise ValueError("cnn_path.indices needs index_stats (pipeline mean and sd)")
                self.indices = BurnIndices(
                    index_stats["mean"],
                    index_stats["sd"],
                    cnn["index_bands"],
                    float(cnn["index_eps"]),
                    float(cnn["rbr_offset"]),
                    float(cnn["rbr_min_denominator"]),
                    float(cnn["index_clip"]),
                )
            head_levels = [cnn_fuse[0] + index_channels, *cnn_fuse[1:]]
            self.cnn_head = CnnHead(head_levels, int(cnn["head_channels"]), int(classes))
            self.cnn_aux = float(cnn["aux_weight"]) > 0
            if self.cnn_aux and fuel is not None:
                raise ValueError("the fuel head and cnn_path.aux_weight cannot train together")

    def window_offsets(self, b: int, height: int, width: int) -> Tensor:
        """Random position-window origins (2B, 2) for a training batch: one per pair, used
        by both dates; uniform over every window of the table, from the global generator."""
        grid = self.encoder.pos_table.shape[0]
        rows, cols = height // self.encoder.patch_px, width // self.encoder.patch_px
        if rows > grid or cols > grid:
            raise ValueError(f"{rows} x {cols} tokens exceed the {grid} x {grid} position table")
        pair = torch.stack(
            [torch.randint(0, grid - rows + 1, (b,)), torch.randint(0, grid - cols + 1, (b,))],
            dim=1,
        )
        return torch.cat([pair, pair], dim=0)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Map x of shape (B, 2, C, H, W) to logits of shape (B, classes, H, W).

        In training mode with a fuel head: (logits, fuel_logits), fuel_logits of shape
        (B, 2, K, H, W) with slot 0 = x[:, 0] (pre) and slot 1 = x[:, 1] (post). In training
        mode with `cnn_path.aux_weight` > 0: (logits, cnn_logits), both (B, classes, H, W).
        """
        return self._forward(x, self.training and self.fuel_head is not None)

    def forward_fuel(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(logits, fuel_logits) in any mode, for the validation of the fuel head."""
        return self._forward(x, True)  # type: ignore[return-value]

    def _forward(self, x: Tensor, with_fuel: bool) -> Tensor | tuple[Tensor, Tensor]:
        if with_fuel and self.fuel_head is None:
            raise ValueError("the model has no fuel head; set aux.fuel.enabled (run R12)")
        b, dates, _, height, width = x.shape
        if dates != 2:
            raise ValueError(f"expected 2 dates, got {dates}")
        if height % MAX_STRIDE or width % MAX_STRIDE:
            raise ValueError(f"H and W must be multiples of {MAX_STRIDE}, got {height} x {width}")
        second = x[:, 1]
        first_date = second if self.post_only else x[:, 0]
        both = torch.cat([first_date, second], dim=0)
        offsets = self.window_offsets(b, height, width) if self.training else None
        remapped = self.remap(both)
        if self.overlap is not None:
            valid = (both != 0).any(dim=1, keepdim=True)
            remapped = remapped + valid * self.overlap(remapped * valid)
        levels = self.neck(self.encoder(remapped, offsets))  # strides 4, 8, 16, 32
        pre = [f[:b] for f in levels]
        post = [f[b:] for f in levels]
        first = NECK_LEVELS - self.dropout_levels
        for j, drop in enumerate(self.feature_dropout):
            pre[first + j], post[first + j] = drop(pre[first + j], post[first + j])
        fused = [fuse(p, q) for fuse, p, q in zip(self.fuse, pre, post, strict=True)]
        skip4, skip2, skip1 = fused[0], None, None
        if self.branch is not None and self.fuse_branch is not None:
            details = self.branch(both)
            f1, f2, f4 = (
                fuse(d[:b], d[b:]) for fuse, d in zip(self.fuse_branch, details, strict=True)
            )
            skip4, skip2, skip1 = torch.cat([fused[0], f4], dim=1), f2, f1
        skips = [fused[2], fused[1], skip4, skip2, skip1]
        y = fused[3]
        cnn_levels: list[Tensor] = []
        if self.cnn_path is not None:
            cnn_levels = self.cnn_path(both, b)  # strides 2, 4, 8, 16
            for slot, level in enumerate((3, 2, 1, 0)):  # decoder strides 16, 8, 4, 2
                skips[slot] = _cat(skips[slot], cnn_levels[level])
        if self.indices is not None:
            indices = self.indices(first_date, second)
            pooled = [pool_indices(indices, stride) for stride in INDEX_STRIDES]
            for slot, level in zip((4, 3, 2), pooled, strict=True):  # strides 1, 2, 4
                skips[slot] = _cat(skips[slot], level)
            cnn_levels[0] = torch.cat([cnn_levels[0], pooled[1]], dim=1)  # stride 2
        sizes = [(height // s, width // s) for s in DECODER_STRIDES]
        for block, skip, (h, w) in zip(self.decoder, skips, sizes, strict=True):
            y = block(y, h, w, skip_connection=skip)
        logits = self.head(y)
        if self.cnn_head is not None:
            cnn_logits = self.cnn_head(cnn_levels, (height, width))
            logits = logits + cnn_logits
            if self.cnn_aux and self.training:
                return logits, cnn_logits
        if not with_fuel or self.fuel_head is None:
            return logits
        # The head reads the neck outputs after the shared channel mask, [pre; post] as one
        # batch, and feeds nothing back: `logits` above does not depend on it.
        masked = [
            levels[i] if i < first else torch.cat([pre[i], post[i]], dim=0)
            for i in range(NECK_LEVELS - self.fuel_levels, NECK_LEVELS)
        ]
        return logits, fuel_logits_per_date(self.fuel_head, masked, (height, width))


def freeze_base(encoder: PrithviViT) -> None:
    """Freeze every pretrained parameter; LoRA and Canon parameters stay trainable."""
    for p in encoder.parameters():
        p.requires_grad_(False)
    for module in encoder.modules():
        if isinstance(module, LoRA | CanonMixer):
            for p in module.parameters():
                p.requires_grad_(True)


def base_state_keys(encoder: PrithviViT) -> set[str]:
    """State-dict keys of the pretrained base: every key except LoRA and Canon keys and the
    position table (built from the config)."""
    added = {
        f"{name}.{key}"
        for name, module in encoder.named_modules()
        if isinstance(module, LoRA | CanonMixer)
        for key in module.state_dict()
    }
    return set(encoder.state_dict()) - added - set(_DERIVED_KEYS)


def _same_tensor(a: Tensor, b: Tensor) -> bool:
    """Equal dtype, device, shape and values (torch.equal alone ignores the dtype)."""
    return a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)


def share_frozen_base(encoders: Sequence[PrithviViT]) -> None:
    """Point encoders[1:] at the base parameters and the position table of encoders[0].

    For a fold ensemble in one ONNX file: the dynamo exporter stores a weight once only when
    the members hold the same object; equal copies are stored again (measured for 5 ViT-L
    folds: 1.29 GiB tied, about 5.8 GiB untied, limit 2 GiB). Raises ValueError, and changes
    nothing, unless every base tensor and the position table equal the first encoder's bit
    for bit, with the same dtype and device. LoRA and Canon parameters stay per encoder.
    """
    if not encoders:
        raise ValueError("no encoders to tie")
    reference = encoders[0]
    keys = sorted(base_state_keys(reference))
    ref_params = dict(reference.named_parameters())
    ref_state = reference.state_dict()
    missing = [k for k in keys if k not in ref_params]
    if missing:
        raise ValueError(f"base keys that are not parameters cannot be tied: {missing[:3]}")
    for k, enc in enumerate(encoders[1:], start=1):
        if base_state_keys(enc) != set(keys):
            raise ValueError(f"encoder {k} has other base keys than encoder 0")
        own = enc.state_dict()
        unequal = [key for key in keys if not _same_tensor(own[key], ref_state[key])]
        if unequal or not _same_tensor(enc.pos_table, reference.pos_table):
            raise ValueError(f"encoder {k} differs from encoder 0 in its base: {unequal[:3]}")
    for enc in encoders[1:]:
        for key in keys:
            owner, _, leaf = key.rpartition(".")
            setattr(enc.get_submodule(owner) if owner else enc, leaf, ref_params[key])
        enc.pos_table = reference.pos_table


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(functools.partial(handle.read, 1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_position_buffer(stored: Tensor, encoder: PrithviViT, path: str | Path) -> None:
    """Refuse a checkpoint whose stored positions (frame 0 of the pretraining grid) are not
    the sin-cos formula of `grid_position_embedding`."""
    grid, dim = encoder.pretrain_grid, encoder.dim
    tokens = grid * grid
    if stored.ndim != 3 or stored.shape[0] != 1 or stored.shape[2] != dim:
        raise ValueError(f"{path}: pos_embed has shape {tuple(stored.shape)}")
    if stored.shape[1] < 1 + tokens or (stored.shape[1] - 1) % tokens:
        raise ValueError(f"{path}: pos_embed {tuple(stored.shape)} is not a {grid} x {grid} grid")
    expected = grid_position_embedding(dim, grid, grid)
    frame0 = stored[0, 1 : 1 + tokens].float()
    if not bool(torch.all(stored[0, 0] == 0)) or not torch.allclose(
        frame0, expected, rtol=0.0, atol=_POSITION_ATOL
    ):
        raise ValueError(f"{path}: pos_embed is not the 3-D sin-cos formula on {grid} x {grid}")


def load_pretrained_encoder(encoder: PrithviViT, path: str | Path, sha256: str) -> None:
    """Load the pretrained base of a Prithvi-EO-2.0 checkpoint into `encoder`.

    Refuses a file whose SHA-256 differs from `sha256`. Reads with `weights_only=True`, keeps
    the `encoder.*` keys, requires the stored `pos_embed`, checks it against the sin-cos
    formula and drops it, drops the time/location encoders, and squeezes the time axis of the
    Conv3d patch weight (D, C, 1, p, p). Raises ValueError unless the kept keys equal the base
    keys of `encoder` with equal shapes. LoRA, Canon and the position table keep their values.
    """
    digest = file_sha256(path)
    if digest != str(sha256).lower():
        raise ValueError(f"{path}: SHA-256 {digest} differs from the pinned {sha256}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"{path}: expected a state dict, got {type(state).__name__}")
    if CHECKPOINT_PREFIX + _POSITION_KEY not in state:
        raise ValueError(f"{path}: no {CHECKPOINT_PREFIX}{_POSITION_KEY}; position scheme unknown")
    kept: dict[str, Tensor] = {}
    for key, value in state.items():
        if not key.startswith(CHECKPOINT_PREFIX):
            continue
        name = key[len(CHECKPOINT_PREFIX) :]
        if name == _POSITION_KEY:
            _check_position_buffer(value, encoder, path)
            continue
        if name.startswith(_DROPPED_PREFIXES):
            continue
        if name == "patch_embed.proj.weight":
            if value.ndim != 5 or value.shape[2] != 1:
                raise ValueError(
                    f"{path}: patch weight {tuple(value.shape)} is not (D, C, 1, p, p)"
                )
            value = value[:, :, 0]
        kept[name] = value
    expected = base_state_keys(encoder)
    missing, unexpected = sorted(expected - kept.keys()), sorted(kept.keys() - expected)
    if missing or unexpected:
        raise ValueError(f"{path}: missing base keys {missing[:5]}, unexpected {unexpected[:5]}")
    own = encoder.state_dict()
    wrong = [k for k in kept if tuple(kept[k].shape) != tuple(own[k].shape)]
    if wrong:
        k = wrong[0]
        raise ValueError(f"{path}: {k} is {tuple(kept[k].shape)}, expected {tuple(own[k].shape)}")
    result = encoder.load_state_dict(kept, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & expected:
        raise ValueError(f"{path}: load left base keys unset: {result}")


def pretrained_url(weights_cfg: Mapping[str, Any]) -> str:
    """Download URL of the pinned checkpoint: repository, revision (a commit) and file."""
    return (
        f"https://huggingface.co/{weights_cfg['repo']}/resolve/"
        f"{weights_cfg['revision']}/{weights_cfg['file']}"
    )


def pretrained_path(weights_cfg: Mapping[str, Any], cache_dir: str | Path) -> Path:
    """Local path of the pinned checkpoint: cache_dir / repo ('/' as '--') / revision / file."""
    repo = str(weights_cfg["repo"]).replace("/", "--")
    return Path(cache_dir) / repo / str(weights_cfg["revision"]) / str(weights_cfg["file"])


def fetch_pretrained(
    weights_cfg: Mapping[str, Any], cache_dir: str | Path, download: bool = False
) -> Path:
    """Return the pinned checkpoint under `cache_dir`.

    A missing file raises FileNotFoundError unless `download` is True (the 300M file is
    1.33 GB, so a download is always an explicit choice). A download goes to a temporary file
    of its own (concurrent fold jobs do not collide) and replaces the target only after its
    SHA-256 matches the pin; the URL carries no key or token. `load_pretrained_encoder` checks
    the SHA-256 again on every load.
    """
    target = pretrained_path(weights_cfg, cache_dir)
    if target.exists():
        return target
    url = pretrained_url(weights_cfg)
    if not download:
        raise FileNotFoundError(f"{target} is missing; download it from {url} (download=True)")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".partial", dir=target.parent
    )
    os.close(handle)
    try:
        torch.hub.download_url_to_file(url, partial, progress=False)
        digest = file_sha256(partial)
        if digest != str(weights_cfg["sha256"]).lower():
            raise ValueError(
                f"download SHA-256 {digest} differs from the pin {weights_cfg['sha256']}"
            )
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return target


def _grid(px: int, patch_px: int, name: str) -> int:
    if px % patch_px:
        raise ValueError(f"{name}={px} px is not a multiple of model.vit.patch_px={patch_px}")
    return px // patch_px


def build_vitsiam(
    train_cfg: Config | Mapping[str, Any],
    norm_stats: Mapping[str, Sequence[float]],
    checkpoint: str | Path | None,
    fuel_head: bool = True,
    cnn_weights: bool = False,
) -> ViTSiam:
    """Build `vitsiam` from `model.vit` of the training config.

    `norm_stats` holds the pipeline statistics `mean` and `sd` (one per band, reflectance,
    pipeline band order). `checkpoint` is the pinned Prithvi file (see `fetch_pretrained`);
    None leaves the base randomly initialised (export checks). The base is frozen
    after loading. The position table covers the inference tile (`selection.tile_px`). Call
    `loop.seed_run` first: LoRA and every new module draw their initial weights from the
    seeded generator. The fuel head is built when `aux.fuel.enabled` is true, unless
    `fuel_head` is False (export).

    Run R11f: `model.vit.cnn_path` (absent or null: R11) adds the CNN change path, its
    head and the burn-index channels (`ViTSiam`). `cnn_weights` loads the smp encoder weights
    `cnn_path.weights` (a training build; the export builds the CNN encoder
    random and loads a state).
    """
    model_cfg = train_cfg["model"]
    vit_cfg = model_cfg["vit"]
    bands = int(train_cfg["input"]["bands_per_date"])
    if int(model_cfg["in_channels"]) != bands:
        raise ValueError(f"model.in_channels={model_cfg['in_channels']} differs from {bands} bands")
    pre_norm = vit_cfg["pretrained_norm"]
    for name, values in (
        ("norm_stats.mean", norm_stats["mean"]),
        ("norm_stats.sd", norm_stats["sd"]),
        ("pretrained_norm.mean", pre_norm["mean"]),
        ("pretrained_norm.sd", pre_norm["sd"]),
    ):
        if len(values) != bands:
            raise ValueError(f"{name} has {len(values)} values, expected {bands}")
    patch_px = int(vit_cfg["patch_px"])
    lora_cfg = vit_cfg["lora"]
    encoder = PrithviViT(
        in_channels=bands,
        dim=int(vit_cfg["embed_dim"]),
        depth=int(vit_cfg["depth"]),
        heads=int(vit_cfg["heads"]),
        mlp_ratio=float(vit_cfg["mlp_ratio"]),
        patch_px=patch_px,
        eps=float(vit_cfg["ln_eps"]),
        taps=[int(t) for t in vit_cfg["taps"]],
        lora_rank=int(lora_cfg["rank"]),
        lora_alpha=float(lora_cfg["alpha"]),
        lora_targets=[str(t) for t in lora_cfg["targets"]],
        canon_blocks=int(vit_cfg["canon_blocks"]),
        pretrain_grid=_grid(int(vit_cfg["pretrain_px"]), patch_px, "model.vit.pretrain_px"),
        table_grid=_grid(int(train_cfg["selection"]["tile_px"]), patch_px, "selection.tile_px"),
    )
    if checkpoint is not None:
        load_pretrained_encoder(encoder, checkpoint, str(vit_cfg["weights"]["sha256"]))
    freeze_base(encoder)
    remap = BandRemap(
        mean=[float(v) for v in norm_stats["mean"]],
        sd=[float(v) for v in norm_stats["sd"]],
        pre_mean=[float(v) for v in pre_norm["mean"]],
        pre_sd=[float(v) for v in pre_norm["sd"]],
        dn_per_unit=float(pre_norm["dn_per_unit"]),
    )
    drop_cfg = model_cfg["dropout"]["siamese"]
    return ViTSiam(
        encoder,
        remap,
        in_channels=bands,
        neck_channels=int(vit_cfg["neck_channels"]),
        branch_channels=[int(c) for c in vit_cfg["branch_channels"]],
        decoder_channels=[int(c) for c in vit_cfg["decoder_channels"]],
        classes=int(model_cfg["classes"]),
        dropout_p=float(drop_cfg["p"]),
        dropout_levels=int(drop_cfg["levels"]),
        fuel=fuel_head_settings(train_cfg) if fuel_head else None,
        cnn=vit_cfg.get("cnn_path"),
        cnn_weights=cnn_weights,
        index_stats=norm_stats,
        overlap_kernel_px=vit_cfg.get("overlap_kernel_px"),
        post_only=vit_cfg.get("post_only", False),
    )
