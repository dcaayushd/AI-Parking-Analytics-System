"""Training-only dependencies for the calibrated slot CNN. Serving uses OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import ceil

import numpy as np
import torch
from onnx import checker
from torch import nn

from app.vision.slot_patches import SIZE

SEED = 42
BATCH_SIZE = 1024
EPOCHS = 12
OCCLUSION_PROBABILITY = 0.35


def training_device(requested: str) -> str:
    devices = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        return next(name for name, available in devices.items() if available)
    if not devices.get(requested):
        raise ValueError(f"Training device {requested!r} unavailable. Try --device cpu.")
    return requested


@dataclass(frozen=True)
class Export:
    onnx: np.ndarray
    reference_logits: np.ndarray
    torch_version: str


def _network(*, wide: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 3
    for width in (16, 32, 64):
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                ]
            )
            channels = width
        layers.append(nn.MaxPool2d(2))
    # The wider crop includes more neighboring stalls. Pool only central
    # activations after the last convolution to keep the target in focus.
    return nn.Sequential(
        *layers,
        nn.Conv2d(channels, 64, 3, padding=0 if wide else 1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.AvgPool2d(2 if wide else 4),
        nn.Flatten(),
        nn.Linear(64, 1),
    )


def _corner_masks(device: str) -> torch.Tensor:
    """Soft diagonal occluders. Every mask leaves the center of the target visible."""
    grid = torch.arange(SIZE, dtype=torch.float32, device=device)
    masks = []
    for width in (14, 18, 22, 25):
        for slope in (0.75, 1.0, 1.33):
            distance = width - grid[:, None] * slope - grid[None, :] / slope
            mask = (0.5 + distance * 0.5).clamp(0, 1)
            masks.extend([mask, mask.flip(0), mask.flip(1), mask.flip((0, 1))])
    return torch.stack(masks)[:, None]


def _augment(
    x: torch.Tensor, rng: np.random.RandomState, masks: torch.Tensor | None = None
) -> torch.Tensor:
    if masks is not None and rng.rand() < OCCLUSION_PROBABILITY:
        # Use the center of another randomly shuffled training crop as an
        # intrusion from a neighboring space. Preserve the target's label.
        ids = torch.from_numpy(rng.randint(0, len(masks), size=len(x))).to(x.device)
        donor = x.roll(shifts=(1, 14, 14), dims=(0, 2, 3))
        x = torch.lerp(x, donor, masks.index_select(0, ids))
    # Each crop includes at least three pixels of context. Shifts of up to two pixels
    # simulate calibration jitter without clipping the stall itself.
    top, left = rng.randint(0, 5, 2)
    padded = nn.functional.pad(x, (2, 2, 2, 2), mode="replicate")
    x = padded[:, :, top : top + SIZE, left : left + SIZE]
    if rng.rand() < 0.5:
        x = x.flip(2)
    if rng.rand() < 0.5:
        x = x.flip(3)
    # Random contrast, exposure and color cast for each observation.
    jitter = torch.rand((len(x), 5, 1, 1), device=x.device)
    return (
        x * (0.65 + 0.7 * jitter[:, :1])
        + (jitter[:, 1:2] - 0.5) * 0.50
        + (jitter[:, 2:] - 0.5) * 0.10
    ).clamp(-1.0, 1.0)


def _export(model: nn.Sequential, patches: np.ndarray) -> Export:
    model.cpu().eval()
    # Exercise a nontrivial batch through both runtimes before publishing.
    examples = torch.from_numpy(patches[:16]).permute(0, 3, 1, 2).float() / 127.5 - 1
    with torch.no_grad():
        reference = model(examples)[:, 0].numpy()
    buffer = BytesIO()
    torch.onnx.export(
        model,
        (examples[:1],),
        buffer,
        opset_version=15,
        dynamo=False,
        input_names=["patches"],
        output_names=["logits"],
        dynamic_axes={"patches": {0: "slots"}, "logits": {0: "slots"}},
    )
    payload = buffer.getvalue()
    checker.check_model(payload)
    return Export(np.frombuffer(payload, dtype=np.uint8), reference, str(torch.__version__))


def train_network(
    patches: np.ndarray,
    labels: np.ndarray,
    device: str,
    *,
    wide: bool = False,
    occlusions: bool = False,
) -> Export:
    rng = np.random.RandomState(SEED)
    torch.manual_seed(SEED)
    # Keep compact uint8 crops in contiguous channel-first order. Only expand
    # a batch to float32 at a time.
    images = torch.from_numpy(patches).permute(0, 3, 1, 2).contiguous().to(device)
    targets = torch.from_numpy(labels.astype(np.float32)).to(device)
    model = _network(wide=wide).to(device)
    masks = _corner_masks(device) if occlusions else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015, foreach=False)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.003,
        epochs=EPOCHS,
        steps_per_epoch=ceil(len(labels) / BATCH_SIZE),
        pct_start=0.12,
        cycle_momentum=False,
    )
    print(f"Training on {len(labels)} slots using {device}", flush=True)
    for epoch in range(EPOCHS):
        indices = torch.from_numpy(rng.permutation(len(labels))).to(device)
        total = torch.zeros((), device=device)
        for ix in indices.split(BATCH_SIZE):
            batch = images.index_select(0, ix).float() / 127.5 - 1
            logits = model(_augment(batch, rng, masks).contiguous())[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, targets.index_select(0, ix)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(ix)
        mean_loss = float(total) / len(labels)
        if not np.isfinite(mean_loss):
            raise ValueError("Non-finite training loss")
        print(f"Epoch {epoch + 1}/{EPOCHS} loss={mean_loss:.6f}", flush=True)
    return _export(model, patches)
