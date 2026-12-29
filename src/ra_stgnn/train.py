"""Multitask training with validation Brier-skill early stopping (blueprint section 10)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .models import SPECS, count_parameters


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def make_batch(prepared, issue: np.ndarray, device) -> dict:
    window = issue[:, None] + np.arange(-prepared.history + 1, 1)[None, :]
    target = issue + prepared.lead

    def tensor(array, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)

    rain = prepared.rain[target]
    return {
        "x": tensor(prepared.x[window]),
        "context": tensor(prepared.context[issue]),
        "context_seq": tensor(prepared.context[window]),
        "wind": tensor(prepared.wind[issue]),
        "rain": tensor(np.nan_to_num(rain)),
        "event": tensor(prepared.events[target]),
        "mask": tensor(np.isfinite(rain), torch.bool),
        "regime": tensor(prepared.regime[issue], torch.long),
    }


def forward(model, batch):
    return model(batch["x"], batch["context"], batch["context_seq"], batch["wind"])


def multitask_loss(rain_hat, logit, gate_logits, batch, spec, cfg, pos_weight) -> torch.Tensor:
    mask = batch["mask"]
    amount = F.huber_loss(torch.log1p(rain_hat[mask]), torch.log1p(batch["rain"][mask]),
                          delta=cfg["huber_delta"])
    target = batch["event"][mask]
    z = logit[mask]
    if spec.event_loss == "weighted":
        event = F.binary_cross_entropy_with_logits(z, target, pos_weight=z.new_tensor(pos_weight))
    elif spec.event_loss == "focal":
        raw = F.binary_cross_entropy_with_logits(z, target, reduction="none")
        event = (((1 - torch.exp(-raw)) ** 2) * raw).mean()
    else:
        event = F.binary_cross_entropy_with_logits(z, target)
    loss = cfg["lambda_rain"] * amount + cfg["lambda_event"] * event
    if spec.supervise and gate_logits is not None and cfg["lambda_gate"] > 0:
        known = batch["regime"] >= 0
        if known.any():
            loss = loss + cfg["lambda_gate"] * F.cross_entropy(gate_logits[known], batch["regime"][known])
    return loss


@torch.no_grad()
def predict(model, prepared, issue: np.ndarray, device, batch_size: int):
    """Return rain [S,N], probability [S,N] and gate weights [S,R] (or None)."""
    model.eval()
    rain, prob, gates = [], [], []
    for start in range(0, len(issue), batch_size):
        batch = make_batch(prepared, issue[start:start + batch_size], device)
        r, logit, gate_logits = forward(model, batch)
        rain.append(r.cpu().numpy())
        prob.append(torch.sigmoid(logit).cpu().numpy())
        if gate_logits is not None:
            gates.append(torch.softmax(gate_logits, dim=-1).cpu().numpy())
        elif getattr(model, "experts", 1) > 1:
            gates.append(np.full((len(r), model.experts), 1.0 / model.experts))
    return (np.concatenate(rain), np.concatenate(prob),
            np.concatenate(gates) if gates else None)


def brier_skill(prob, prepared, issue) -> float:
    target = issue + prepared.lead
    valid = np.isfinite(prepared.rain[target])
    event = prepared.events[target][valid]
    reference = np.mean((prepared.clim_p[target][valid] - event) ** 2)
    return float(1 - np.mean((prob[valid] - event) ** 2) / max(reference, 1e-12))


def train_model(model, name: str, prepared, cfg: dict, seed: int, run_dir: Path) -> dict:
    train_cfg = cfg["train"]
    spec = SPECS[name]
    device = pick_device(train_cfg["device"])
    model.to(device)
    issue_train, issue_val = prepared.samples["train"], prepared.samples.get("val")
    if issue_val is None or len(issue_val) == 0:
        raise ValueError("A non-empty validation split is required for early stopping")

    target = issue_train + prepared.lead
    labels = prepared.events[target][np.isfinite(prepared.rain[target])]
    pos_weight = float((~labels).sum() / max(labels.sum(), 1))

    optimiser = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])
    use_amp = train_cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best, best_epoch, history, started = -np.inf, 0, [], time.time()
    size = train_cfg["batch_size"]
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        model.train()
        order = rng.permutation(issue_train)
        total, batches = 0.0, 0
        for start in range(0, len(order), size):
            batch = make_batch(prepared, order[start:start + size], device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                rain_hat, logit, gate_logits = forward(model, batch)
            loss = multitask_loss(rain_hat.float(), logit.float(), gate_logits, batch, spec,
                                  train_cfg, pos_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["clip"])
            scaler.step(optimiser)
            scaler.update()
            total += float(loss.detach())
            batches += 1
        _, prob, _ = predict(model, prepared, issue_val, device, size)
        skill = brier_skill(prob, prepared, issue_val)
        history.append({"epoch": epoch, "train_loss": total / batches, "val_bss": skill})
        if skill > best:
            best, best_epoch = skill, epoch
            torch.save(model.state_dict(), run_dir / "checkpoint.pt")
        elif epoch - best_epoch >= train_cfg["patience"]:
            break

    info = {
        "model": name, "ablation_id": spec.ablation_id, "seed": seed,
        "best_epoch": best_epoch, "best_val_bss": best, "parameters": count_parameters(model),
        "hidden": getattr(model, "hidden", None), "train_seconds": round(time.time() - started, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else None,
        "history": history,
    }
    (run_dir / "train.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
