"""Models with network dropout.

- `SiamConcDrop` and `SiamDiffDrop` subclass the TorchGeo `FCSiamConc` and `FCSiamDiff`.
  In training, one channel mask is shared by both dates on the deepest encoder levels,
  before fusion. Dropout has no weights, so the state-dict keys are the TorchGeo keys.
  In eval mode the models give the TorchGeo output, so the export contract holds.
- `B5` is the spectral-only baseline: 1 x 1 convolutions on the 12 standardized bands.
- `TwelveBand` reshapes the 12-band input (B, 12, H, W) to (B, 2, 6, H, W) for the
  Siamese models.
- `vitsiam` is the ViT shared-encoder Siamese model of `burnmap.train.vit`;
  `build_model` builds it and wraps it in `TwelveBand` like the TorchGeo models.
- `FuelHead` (run R12) is a training-only head that predicts the fuel group of each
  date from the shared encoder. It is built only when `aux.fuel.enabled` is true. Then, in
  training mode, a Siamese model returns `(logit, fuel_logits)`; in eval mode, and always
  without the head, it returns `logit` only. The head never feeds the change decoder, and
  `without_fuel_head` drops its tensors from a checkpoint before export, so the export
  contract does not change.

Rasters are tiles of the fire UTM grid (EPSG:326zz). The models are pixel-grid
operators: they do not change the grid, and they use no distances or areas.
Every value comes from `configs/train_v1.yaml`. Fixed structure of the fuel head, as the
ResNet-34 stages are for the encoder: 1 x 1 lateral convolutions, bilinear resizes
(align_corners false), one 3 x 3 convolution, one 1 x 1 classifier.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchgeo.models import FCSiamConc, FCSiamDiff

from burnmap.config import Config

B5_ARCH = "b5"
VIT_ARCH = "vitsiam"
# Attribute name of the fuel head on a Siamese model, and so one part of its state-dict keys.
FUEL_HEAD = "fuel_head"
# Config key aux.fuel.levels: the fuel head reads the deepest `levels` encoder levels (4:
# strides 4, 8, 16 and 32, ResNet-34 levels 2 to 5; the 4 neck outputs of vitsiam).
FUEL_LEVELS_KEY = "levels"

# Sentinel: take `model.encoder_weights` from the config. Callers pass None for no weights.
_FROM_CONFIG: Any = object()


class SharedChannelDropout(nn.Module):
    """Drop the same channels on both dates.

    In training mode with p > 0, one mask of shape (B, C, 1, 1) is drawn with keep
    probability 1 - p and scaled by 1 / (1 - p). It multiplies the features of both dates,
    so dropout never makes a false change between the dates. In eval mode, or with p = 0,
    the inputs are returned unchanged.
    """

    def __init__(self, p: float) -> None:
        super().__init__()
        p = float(p)
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout p must be in [0, 1), got {p}")
        self.p = p

    def forward(self, f1: Tensor, f2: Tensor) -> tuple[Tensor, Tensor]:
        """Apply one shared channel mask to two feature maps of shape (B, C, H, W)."""
        if f1.shape != f2.shape:
            raise ValueError(f"feature shapes differ: {tuple(f1.shape)} and {tuple(f2.shape)}")
        if not self.training or self.p == 0.0:
            return f1, f2
        keep = 1.0 - self.p
        # Same construction as torch feature dropout: the mask has the dtype of the features.
        mask = f1.new_empty((f1.shape[0], f1.shape[1], 1, 1)).bernoulli_(keep).div_(keep)
        return f1 * mask, f2 * mask

    def extra_repr(self) -> str:
        return f"p={self.p}"


def _resize(t: Tensor, size: tuple[int, int]) -> Tensor:
    """Bilinear resize to `size` = (rows, columns) in float32, also under mixed precision."""
    return F.interpolate(t.float(), size=size, mode="bilinear", align_corners=False)


class FuelHead(nn.Module):
    """Light FPN-style head that predicts the fuel group of one image.

    Training only (run R12). `forward(features, size)` takes one feature map per level of
    one image batch, shallow to deep, with `in_channels[i]` channels at level i; level 0 has
    the finest grid (stride 4 in both arms). Each level goes through a 1 x 1 convolution to
    `head_channels`, is resized to the grid of level 0 and summed. Then: a 3 x 3 convolution
    with BatchNorm and ReLU, a 1 x 1 convolution to `classes`, and a resize to `size`, the
    (rows, columns) of the input tile. Returns float32 logits (N, classes, rows, columns) on
    the pixel grid of the input tile; class k is fuel group k of `aux.fuel.classes`.
    """

    def __init__(self, in_channels: Sequence[int], head_channels: int, classes: int) -> None:
        super().__init__()
        in_channels = [int(c) for c in in_channels]
        head_channels, classes = int(head_channels), int(classes)
        if not in_channels or min(in_channels) < 1 or head_channels < 1 or classes < 2:
            raise ValueError(
                f"the fuel head needs levels, channels >= 1 and classes >= 2: "
                f"{in_channels}, {head_channels}, {classes}"
            )
        self.lateral = nn.ModuleList(
            nn.Conv2d(c, head_channels, kernel_size=1) for c in in_channels
        )
        self.smooth = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.classify = nn.Conv2d(head_channels, classes, kernel_size=1)

    def forward(self, features: Sequence[Tensor], size: tuple[int, int]) -> Tensor:
        if len(features) != len(self.lateral):
            raise ValueError(f"the fuel head takes {len(self.lateral)} levels, got {len(features)}")
        target = (int(features[0].shape[-2]), int(features[0].shape[-1]))
        total: Tensor | None = None
        for lateral, feature in zip(self.lateral, features, strict=True):
            level = lateral(feature)
            if (int(level.shape[-2]), int(level.shape[-1])) != target:
                level = _resize(level, target)
            total = level if total is None else total + level
        return _resize(self.classify(self.smooth(total)), (int(size[0]), int(size[1])))


def fuel_levels(train_cfg: Config | Mapping[str, Any]) -> int:
    """`aux.fuel.levels` of the config: the deepest encoder levels the fuel head reads.

    Raises ValueError when the key is missing or is not a positive integer.
    """
    fuel = train_cfg["aux"]["fuel"]
    if FUEL_LEVELS_KEY not in fuel:
        raise ValueError(
            f"the config has no aux.fuel.{FUEL_LEVELS_KEY}: the number of deepest encoder "
            "levels that the fuel head reads"
        )
    levels = fuel[FUEL_LEVELS_KEY]
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 1:
        raise ValueError(f"aux.fuel.{FUEL_LEVELS_KEY} must be a positive integer, got {levels!r}")
    return levels


def fuel_head_settings(train_cfg: Config | Mapping[str, Any]) -> dict[str, int] | None:
    """`FuelHead` settings from `aux.fuel` of the config: head_channels, classes and levels
    (`fuel_levels`); None when `aux.fuel.enabled` is false."""
    fuel = train_cfg["aux"]["fuel"]
    if not bool(fuel["enabled"]):
        return None
    return {
        "head_channels": int(fuel["head_channels"]),
        "classes": int(fuel["classes"]),
        "levels": fuel_levels(train_cfg),
    }


def fuel_logits_per_date(head: FuelHead, both: Sequence[Tensor], size: tuple[int, int]) -> Tensor:
    """Fuel logits (B, 2, K, rows, columns) of both dates from one head call.

    `both` holds one map per level with batch 2B: the first date in [:B], the second in
    [B:], after the shared channel mask. One call, so the BatchNorm of the head sees both
    dates. Slot 0 of the result is the first date (x[:, 0]) and slot 1 the second (x[:, 1]).
    """
    out = head(both, size)
    b = out.shape[0] // 2
    return torch.stack([out[:b], out[b:]], dim=1)


def without_fuel_head(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """A state dict without the fuel-head tensors (the head is removed before export).

    Drops every key that has the part `fuel_head` (for example
    `siamese.fuel_head.classify.weight`). The result loads strictly into the same model built
    without the head (`build_model(..., fuel_head=False)`).
    """
    return {key: value for key, value in state.items() if FUEL_HEAD not in key.split(".")}


def _add_feature_dropout(model: FCSiamConc | FCSiamDiff, p: float, levels: int) -> None:
    """Attach one SharedChannelDropout per dropped level to a TorchGeo Siamese model."""
    fused_levels = len(model.encoder.out_channels) - 1
    levels = int(levels)
    if not 0 <= levels <= fused_levels:
        raise ValueError(f"levels must be in [0, {fused_levels}], got {levels}")
    model.dropout_levels = levels
    # Entry j acts on fused level (fused_levels - levels + 1 + j): shallow to deep.
    model.feature_dropout = nn.ModuleList(SharedChannelDropout(p) for _ in range(levels))


def _add_fuel_head(model: FCSiamConc | FCSiamDiff, fuel: Mapping[str, int] | None) -> None:
    """Attach the fuel head, or None, to a TorchGeo Siamese model.

    Called last in `__init__`: the head draws its initial weights after every other module,
    so a model with the head starts from the values of the model without it.
    """
    channels = list(model.encoder.out_channels)[1:]
    if fuel is None:
        model.fuel_head = None
        model.fuel_levels = 0
        return
    levels = int(fuel["levels"])
    if not 1 <= levels <= len(channels):
        raise ValueError(
            f"aux.fuel.levels={levels}: the encoder has {len(channels)} levels after the input"
        )
    model.fuel_levels = levels
    model.fuel_head = FuelHead(channels[-levels:], int(fuel["head_channels"]), int(fuel["classes"]))


def _siamese_forward(
    model: FCSiamConc | FCSiamDiff,
    x: Tensor,
    fuse: Callable[[Tensor, Tensor], Tensor],
    with_fuel: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    """TorchGeo FCSiam forward with the shared mask on the deepest fused levels.

    x has shape (B, 2, C, H, W): x[:, 0] is the first date, x[:, 1] the second.
    `fuse(f2, f1)` is the TorchGeo fusion of one level. Returns (B, classes, H, W) logits.
    With `with_fuel` it returns (logits, fuel_logits): the fuel head reads the per-date
    features of the `aux.fuel.levels` deepest levels after the shared channel mask, and its output
    (B, 2, K, H, W) goes to the loss only, never to the decoder.
    """
    if with_fuel and model.fuel_head is None:
        raise ValueError("the model has no fuel head; set aux.fuel.enabled (run R12)")
    x1 = x[:, 0]
    x2 = x[:, 1]
    features1, features2 = model.encoder(x1), model.encoder(x2)
    first_dropped = len(features1) - model.dropout_levels
    features = []
    dated: list[Tensor] = []  # per level: [first date; second date] after the shared mask
    for i in range(1, len(features1)):
        f1, f2 = features1[i], features2[i]
        if i >= first_dropped:
            f1, f2 = model.feature_dropout[i - first_dropped](f1, f2)
        features.append(fuse(f2, f1))
        if with_fuel and i >= len(features1) - model.fuel_levels:
            dated.append(torch.cat([f1, f2], dim=0))
    features.insert(0, features2[0])
    decoder_output = model.decoder(features)
    masks: Tensor = model.segmentation_head(decoder_output)
    if not with_fuel:
        return masks
    size = (int(x.shape[-2]), int(x.shape[-1]))
    return masks, fuel_logits_per_date(model.fuel_head, dated, size)


def _concat(f2: Tensor, f1: Tensor) -> Tensor:
    return torch.cat([f2, f1], dim=1)


def _difference(f2: Tensor, f1: Tensor) -> Tensor:
    return f2 - f1


class SiamConcDrop(FCSiamConc):
    """TorchGeo FCSiamConc with a shared channel mask on the deepest `levels` levels.

    `p`, `levels` and `fuel` are keyword-only and are not passed to FCSiamConc. All other
    arguments go to FCSiamConc unchanged. `fuel` (`fuel_head_settings`, or None) adds the
    training-only fuel head as `self.fuel_head`; with None the state-dict keys are
    the TorchGeo keys.
    """

    def __init__(
        self,
        *args: Any,
        p: float,
        levels: int,
        fuel: Mapping[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        _add_feature_dropout(self, p, levels)
        _add_fuel_head(self, fuel)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Map x of shape (B, 2, C, H, W) to logits of shape (B, classes, H, W).

        In training mode with a fuel head: (logits, fuel_logits), fuel_logits of shape
        (B, 2, K, H, W) with slot 0 = x[:, 0] and slot 1 = x[:, 1].
        """
        with_fuel = self.training and self.fuel_head is not None
        return _siamese_forward(self, x, _concat, with_fuel)

    def forward_fuel(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(logits, fuel_logits) in any mode, for the validation of the fuel head."""
        return _siamese_forward(self, x, _concat, True)  # type: ignore[return-value]


class SiamDiffDrop(FCSiamDiff):
    """TorchGeo FCSiamDiff with a shared channel mask on the deepest `levels` levels.

    `p`, `levels` and `fuel` are keyword-only and are not passed to FCSiamDiff. All other
    arguments go to FCSiamDiff unchanged. `fuel` (`fuel_head_settings`, or None) adds the
    training-only fuel head as `self.fuel_head`; with None the state-dict keys are
    the TorchGeo keys.
    """

    def __init__(
        self,
        *args: Any,
        p: float,
        levels: int,
        fuel: Mapping[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        _add_feature_dropout(self, p, levels)
        _add_fuel_head(self, fuel)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Map x of shape (B, 2, C, H, W) to logits of shape (B, classes, H, W).

        In training mode with a fuel head: (logits, fuel_logits), fuel_logits of shape
        (B, 2, K, H, W) with slot 0 = x[:, 0] and slot 1 = x[:, 1].
        """
        with_fuel = self.training and self.fuel_head is not None
        return _siamese_forward(self, x, _difference, with_fuel)

    def forward_fuel(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(logits, fuel_logits) in any mode, for the validation of the fuel head."""
        return _siamese_forward(self, x, _difference, True)  # type: ignore[return-value]


class B5(nn.Module):
    """Spectral-only baseline B5: a per-pixel network of 1 x 1 convolutions.

    `layers` convolutions in total. Each hidden layer is conv 1 x 1, ReLU, Dropout(p).
    The last convolution gives one logit channel. Input (B, in_channels, H, W), output
    (B, 1, H, W) on the same pixel grid.
    """

    def __init__(self, in_channels: int, hidden_channels: int, layers: int, p: float) -> None:
        super().__init__()
        layers = int(layers)
        if layers < 1:
            raise ValueError(f"B5 needs at least one layer, got {layers}")
        modules: list[nn.Module] = []
        channels = int(in_channels)
        for _ in range(layers - 1):
            modules += [
                nn.Conv2d(channels, int(hidden_channels), kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Dropout(float(p)),
            ]
            channels = int(hidden_channels)
        modules.append(nn.Conv2d(channels, 1, kernel_size=1))
        self.net = nn.Sequential(*modules)

    def forward(self, x: Tensor) -> Tensor:
        """Map x of shape (B, in_channels, H, W) to logits of shape (B, 1, H, W)."""
        return self.net(x)


class TwelveBand(nn.Module):
    """Give a Siamese model the 12-band input of the export contract.

    The input (B, dates * bands_per_date, H, W) holds the dates in `input.order` of the
    config, each with `bands_per_date` bands. It is reshaped to (B, dates, bands_per_date,
    H, W), so date slot 0 is pre (channels 0..5) and slot 1 is post (channels 6..11) for
    the order [pre, post]. The wrapped model is `self.siamese`; its state-dict keys are
    the TorchGeo keys (plus `fuel_head.*` when the fuel head is built).
    """

    def __init__(self, siamese: nn.Module, bands_per_date: int, dates: int) -> None:
        super().__init__()
        self.siamese = siamese
        self.bands_per_date = int(bands_per_date)
        self.dates = int(dates)

    def _by_date(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        if c != self.dates * self.bands_per_date:
            raise ValueError(f"expected {self.dates * self.bands_per_date} channels, got {c}")
        return x.reshape(b, self.dates, self.bands_per_date, h, w)

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Map x of shape (B, dates * bands_per_date, H, W) to logits (B, classes, H, W).

        In training mode, a model with the fuel head returns (logits, fuel_logits);
        fuel_logits has shape (B, dates, K, H, W), slot 0 = the first date of `input.order`.
        In eval mode, and without the head, the result is the logits tensor only.
        """
        return self.siamese(self._by_date(x))

    def forward_fuel(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(logits, fuel_logits) in any mode; raises ValueError when there is no fuel head."""
        return self.siamese.forward_fuel(self._by_date(x))


_SIAMESE: dict[str, type[nn.Module]] = {
    "fcsiamconc": SiamConcDrop,
    "fcsiamdiff": SiamDiffDrop,
}


def build_model(
    arch: str,
    train_cfg: Config | Mapping[str, Any],
    encoder_weights: str | None = _FROM_CONFIG,
    *,
    norm_stats: Mapping[str, Sequence[float]] | None = None,
    checkpoint: str | Path | None = None,
    fuel_head: bool = True,
) -> nn.Module:
    """Build one model from the training config.

    `arch` is one of `model.archs` (fcsiamconc, fcsiamdiff and, when the config lists it,
    vitsiam) or "b5". Every model maps (B, 12, H, W) standardized bands to (B, 1, H, W)
    logits on the same pixel grid. `encoder_weights` overrides `model.encoder_weights`; pass
    None for random weights. Siamese models are returned wrapped in `TwelveBand`.

    vitsiam also needs `norm_stats` (the pipeline `mean` and `sd` per band, reflectance) and,
    unless encoder_weights is None, `checkpoint`: the pinned Prithvi file of `model.vit.weights`
    (`vit.fetch_pretrained`). With encoder_weights None the ViT base stays random and no
    checkpoint may be given, so a missing file never trains from a random base silently.

    Fuel head: a Siamese model gets the training-only `FuelHead` when `aux.fuel.enabled`
    is true; then it returns (logits, fuel_logits) in training mode (see `TwelveBand`).
    `fuel_head=False` never builds the head, whatever the config says: the export builds the
    members this way and loads a run R12 checkpoint through `without_fuel_head`. B5 has no
    encoder to share, so B5 with `aux.fuel.enabled` true is refused.
    """
    model_cfg = train_cfg["model"]
    input_cfg = train_cfg["input"]
    bands_per_date = int(input_cfg["bands_per_date"])
    dates = len(input_cfg["order"])
    channels = bands_per_date * dates
    fuel = fuel_head_settings(train_cfg) if fuel_head else None

    if arch == VIT_ARCH:
        if arch not in model_cfg["archs"]:
            raise ValueError(f"{arch!r} is not in model.archs {list(model_cfg['archs'])}")
        if dates != 2:
            raise ValueError(f"a Siamese model takes two dates, input.order has {dates}")
        if norm_stats is None:
            raise ValueError("vitsiam needs norm_stats (pipeline mean and sd per band)")
        if encoder_weights is None:
            if checkpoint is not None:
                raise ValueError("encoder_weights=None builds a random ViT base; drop checkpoint")
        elif encoder_weights is not _FROM_CONFIG:
            raise ValueError(
                f"vitsiam takes its weights from model.vit.weights, not {encoder_weights!r}"
            )
        elif checkpoint is None:
            raise ValueError("vitsiam needs the pinned checkpoint file of model.vit.weights")
        # Imported here because burnmap.train.vit imports SharedChannelDropout from this module.
        from burnmap.train.vit import build_vitsiam

        # The CNN path of run R11f loads its smp weights only in a training build (the
        # pinned base file and the training heads); the export loads every weight from a state.
        siamese = build_vitsiam(
            train_cfg,
            norm_stats=norm_stats,
            checkpoint=checkpoint,
            fuel_head=fuel_head,
            cnn_weights=checkpoint is not None and fuel_head,
        )
        return TwelveBand(siamese, bands_per_date=bands_per_date, dates=dates)
    if norm_stats is not None or checkpoint is not None:
        raise ValueError(f"norm_stats and checkpoint apply to {VIT_ARCH} only, not {arch!r}")

    if arch == B5_ARCH:
        if fuel is not None:
            raise ValueError("B5 has no shared encoder for the fuel head; aux.fuel.enabled is true")
        b5_cfg = model_cfg["b5"]
        if int(b5_cfg["kernel"]) != 1:
            raise ValueError(f"B5 is defined with 1 x 1 convolutions, got {b5_cfg['kernel']}")
        if int(model_cfg["classes"]) != 1:
            raise ValueError(f"B5 gives one logit channel, got classes={model_cfg['classes']}")
        return B5(
            in_channels=channels,
            hidden_channels=int(b5_cfg["hidden_channels"]),
            layers=int(b5_cfg["layers"]),
            p=float(model_cfg["dropout"]["b5"]["p"]),
        )

    if arch not in model_cfg["archs"] or arch not in _SIAMESE:
        raise ValueError(f"unknown arch {arch!r}; use one of {list(model_cfg['archs'])} or b5")
    if int(model_cfg["in_channels"]) != bands_per_date:
        raise ValueError(
            f"model.in_channels={model_cfg['in_channels']} differs from "
            f"input.bands_per_date={bands_per_date}"
        )
    if dates != 2:
        raise ValueError(f"a Siamese model takes two dates, input.order has {dates}")
    weights = model_cfg["encoder_weights"] if encoder_weights is _FROM_CONFIG else encoder_weights
    drop_cfg = model_cfg["dropout"]["siamese"]
    siamese = _SIAMESE[arch](
        encoder_name=model_cfg["encoder"],
        encoder_weights=weights,
        in_channels=int(model_cfg["in_channels"]),
        classes=int(model_cfg["classes"]),
        p=float(drop_cfg["p"]),
        levels=int(drop_cfg["levels"]),
        fuel=fuel,
    )
    return TwelveBand(siamese, bands_per_date=bands_per_date, dates=dates)
