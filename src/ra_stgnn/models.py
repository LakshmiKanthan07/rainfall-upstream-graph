"""Neural forecasters. Every model returns (rain_mm [B,N], event_logit [B,N], gate_logits or None).

All graph variants share one temporal encoder and the same two heads, so that
differences between them come from the spatial mechanism (blueprint sections 9, 13, 15).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Spec:
    ablation_id: str
    kind: str = "dynamic"          # none | fixed | adaptive | dynamic | convlstm
    experts: int = 1
    gate: str = "none"             # none | context | uniform | latent
    regime_features: bool = False  # concatenate gate context to node inputs
    wind: bool = True              # wind-alignment edge feature
    supervise: bool = False        # weak supervision of the gate with trailing states
    rain_only: bool = False
    event_loss: str = "bce"        # bce | weighted | focal
    share_messages: bool = False
    match_capacity_of: str | None = None


_FULL = Spec("FULL", experts=3, gate="context", supervise=True)

SPECS: dict[str, Spec] = {
    "gru": Spec("B2", kind="none"),
    "convlstm": Spec("B3", kind="convlstm"),
    "adaptive_graph": Spec("B4", kind="adaptive"),
    "fixed": Spec("A0", kind="fixed"),
    "dynamic": Spec("A1"),
    "dynamic_regfeat": Spec("A2", regime_features=True),
    "full": _FULL,
    "full_regfeat": replace(_FULL, ablation_id="FULL-R", regime_features=True),  # gate + context as input
    "no_wind": replace(_FULL, ablation_id="A3", wind=False),
    "uniform_gate": replace(_FULL, ablation_id="A4", gate="uniform", supervise=False),
    "latent_moe": replace(_FULL, ablation_id="A5", gate="latent", supervise=False),
    "no_supervision": replace(_FULL, ablation_id="A6", supervise=False),
    "rain_only": replace(_FULL, ablation_id="A7", rain_only=True),
    "weighted_loss": replace(_FULL, ablation_id="A8", event_loss="weighted"),
    "focal_loss": replace(_FULL, ablation_id="A8f", event_loss="focal"),
    "capacity_shared": Spec("A9", match_capacity_of="full"),
    "full_shared_messages": replace(_FULL, ablation_id="FULL-S", share_messages=True),
}


def mlp(n_in: int, n_hidden: int, n_out: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(n_hidden, n_out))


def batched_index(index: torch.Tensor, batch: int, n_nodes: int) -> torch.Tensor:
    offsets = torch.arange(batch, device=index.device)[:, None] * n_nodes
    return (index[None, :] + offsets).reshape(-1)


def edge_softmax(scores: torch.Tensor, group: torch.Tensor, n_groups: int) -> torch.Tensor:
    """Softmax of `scores` [E_total] over edges sharing a destination."""
    scores = scores.float()
    top = scores.new_full((n_groups,), float("-inf"))
    top = top.scatter_reduce(0, group, scores, reduce="amax", include_self=True)
    exp = torch.exp(scores - top[group])
    total = exp.new_zeros(n_groups).index_add(0, group, exp)
    return exp / total[group].clamp_min(1e-12)


class SparseLayer(nn.Module):
    """Residual weighted message passing along directed edges."""

    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.message = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, alpha, src, dst):
        # h [B*N, H]; alpha, src, dst [B*E]
        msg = self.message(h)[src] * alpha[:, None].to(h.dtype)
        agg = torch.zeros(h.shape[0], msg.shape[1], device=h.device, dtype=msg.dtype)
        agg = agg.index_add(0, dst, msg)
        return self.norm(h + self.drop(F.relu(agg)))


class Heads(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.amount = mlp(hidden, hidden, 1, dropout)
        self.event = mlp(hidden, hidden, 1, dropout)

    def forward(self, z):
        return F.softplus(self.amount(z).squeeze(-1).float()), self.event(z).squeeze(-1).float()


class GraphForecaster(nn.Module):
    def __init__(self, spec: Spec, n_features: int, n_context: int, atm_channels: slice,
                 context_atm: slice, graph, static, cfg: dict, hidden: int | None = None):
        super().__init__()
        self.spec = spec
        self.atm_channels, self.context_atm = atm_channels, context_atm
        hidden = hidden or cfg["hidden"]
        self.hidden = hidden
        drop = cfg["dropout"]
        n_nodes = static.shape[0]
        self.register_buffer("static", torch.as_tensor(static, dtype=torch.float32))
        self.register_buffer("src", torch.as_tensor(graph.src, dtype=torch.long))
        self.register_buffer("dst", torch.as_tensor(graph.dst, dtype=torch.long))
        self.register_buffer("edge_attr", torch.as_tensor(graph.attr, dtype=torch.float32))
        self.register_buffer("edge_unit", torch.as_tensor(graph.unit, dtype=torch.float32))

        n_in = n_features + (n_context if spec.regime_features else 0)
        self.encoder = nn.GRU(n_in, hidden, num_layers=1, batch_first=True)
        self.static_embed = nn.Linear(static.shape[1], hidden)
        self.drop = nn.Dropout(drop)

        self.experts = spec.experts
        if spec.kind in ("dynamic", "fixed"):
            share = spec.share_messages
            self.layers = nn.ModuleList(
                nn.ModuleList(SparseLayer(hidden, drop) for _ in range(cfg["layers"]))
                for _ in range(1 if share else spec.experts))
        if spec.kind == "dynamic":
            self.scorers = nn.ModuleList(mlp(2 * hidden + 5, hidden, 1) for _ in range(spec.experts))
        if spec.kind == "fixed":
            distance = torch.as_tensor(graph.distance, dtype=torch.float32)
            scale = distance[distance > 0].median()
            weight = torch.exp(-((distance / scale) ** 2))
            self.register_buffer("fixed_alpha",
                                 weight / weight.new_zeros(n_nodes).index_add(0, self.dst, weight)[self.dst])
        if spec.kind == "adaptive":
            dim = cfg["adaptive_embed"]
            self.emb_src = nn.Parameter(torch.randn(n_nodes, dim) * 0.1)
            self.emb_dst = nn.Parameter(torch.randn(n_nodes, dim) * 0.1)
            self.dense = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(cfg["layers"]))
            self.dense_norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(cfg["layers"]))
        if spec.kind == "none":
            self.local = nn.ModuleList(mlp(hidden, hidden, hidden, drop) for _ in range(cfg["layers"]))
            self.local_norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(cfg["layers"]))

        if spec.gate == "context":
            self.gate = mlp(n_context, hidden, spec.experts)
        elif spec.gate == "latent":
            self.gate = mlp(hidden, hidden, spec.experts)
        self.heads = Heads(hidden, drop)
        # Optional direct path from the issue-day predictors to the heads.
        self.skip = nn.Linear(n_features, hidden) if cfg["skip_issue_day"] else None
        self.n_features = n_features

    def _inputs(self, x, context, context_seq, wind):
        if self.spec.rain_only:
            x, context, context_seq = x.clone(), context.clone(), context_seq.clone()
            x[..., self.atm_channels] = 0
            context[..., self.context_atm] = 0
            context_seq[..., self.context_atm] = 0
            wind = torch.zeros_like(wind)
        return x, context, context_seq, wind

    def edge_features(self, wind, batch: int) -> torch.Tensor:
        """[B, E, 5]: static edge attributes plus issue-time wind alignment at the source."""
        direction = wind / wind.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        align = (direction[:, self.src] * self.edge_unit[None]).sum(-1, keepdim=True)
        if not self.spec.wind:
            align = torch.zeros_like(align)
        return torch.cat([self.edge_attr.expand(batch, -1, -1), align], dim=-1)

    def attention(self, h, wind):
        """Edge weights per expert, each [B*E] and summing to 1 over a destination's edges."""
        batch, n_nodes, _ = h.shape
        edges = self.edge_features(wind, batch)
        group = batched_index(self.dst, batch, n_nodes)
        pair = torch.cat([h[:, self.src], h[:, self.dst], edges], dim=-1)
        return [edge_softmax(scorer(pair).reshape(-1), group, batch * n_nodes) for scorer in self.scorers]

    def forward(self, x, context, context_seq, wind):
        # x [B,L,N,F], context [B,C], context_seq [B,L,C], wind [B,N,2]
        x, context, context_seq, wind = self._inputs(x, context, context_seq, wind)
        batch, length, n_nodes, _ = x.shape
        if self.spec.regime_features:
            x = torch.cat([x, context_seq[:, :, None, :].expand(-1, -1, n_nodes, -1)], dim=-1)
        sequences = x.permute(0, 2, 1, 3).reshape(batch * n_nodes, length, x.shape[-1])
        _, state = self.encoder(sequences)
        h = self.drop(state[-1]).reshape(batch, n_nodes, self.hidden) + self.static_embed(self.static)
        h = h.float()
        flat = h.reshape(batch * n_nodes, self.hidden)
        gate_logits = None

        if self.spec.kind == "none":
            z = flat
            for block, norm in zip(self.local, self.local_norm):
                z = norm(z + block(z))
        elif self.spec.kind == "adaptive":
            adjacency = torch.softmax(F.relu(self.emb_src @ self.emb_dst.T), dim=1)
            z = h
            for lin, norm in zip(self.dense, self.dense_norm):
                agg = torch.matmul(adjacency, z.float())
                z = norm(z + self.drop(F.relu(lin(torch.cat([z, agg], dim=-1)))))
            z = z.reshape(batch * n_nodes, self.hidden)
        else:
            src = batched_index(self.src, batch, n_nodes)
            dst = batched_index(self.dst, batch, n_nodes)
            if self.spec.kind == "fixed":
                alphas = [self.fixed_alpha.repeat(batch)]
            else:
                alphas = self.attention(h, wind)
            outputs = []
            for r, alpha in enumerate(alphas):
                stack = self.layers[0 if self.spec.share_messages else r]
                z = flat
                for layer in stack:
                    z = layer(z, alpha, src, dst)
                outputs.append(z)
            if self.spec.gate == "none":
                z = outputs[0]
            else:
                weights, gate_logits = self.gate_weights(context, h)
                mix = weights.repeat_interleave(n_nodes, dim=0)
                z = sum(mix[:, r:r + 1] * out for r, out in enumerate(outputs))

        if self.skip is not None:
            z = z + self.skip(x[:, -1, :, :self.n_features].reshape(batch * n_nodes, -1))
        rain, logit = self.heads(z)
        return rain.reshape(batch, n_nodes), logit.reshape(batch, n_nodes), gate_logits

    def gate_weights(self, context, h=None):
        if self.spec.gate == "uniform":
            return context.new_full((len(context), self.experts), 1.0 / self.experts), None
        logits = self.gate(context if self.spec.gate == "context" else h.mean(dim=1)).float()
        return torch.softmax(logits, dim=-1), logits


class ConvLSTMForecaster(nn.Module):
    """Gridded comparator on the bounding box of the land nodes (B3)."""

    def __init__(self, n_features: int, row, col, static, cfg: dict):
        super().__init__()
        row = torch.as_tensor(row, dtype=torch.long)
        col = torch.as_tensor(col, dtype=torch.long)
        self.height, self.width = int(row.max() - row.min()) + 1, int(col.max() - col.min()) + 1
        self.register_buffer("cell", (row - row.min()) * self.width + (col - col.min()))
        self.register_buffer("static", torch.as_tensor(static, dtype=torch.float32))
        self.hidden = cfg["convlstm_hidden"]
        n_in = n_features + static.shape[1] + 1
        self.gates = nn.Conv2d(n_in + self.hidden, 4 * self.hidden, 3, padding=1)
        self.head = nn.Sequential(nn.Dropout2d(cfg["dropout"]),
                                  nn.Conv2d(self.hidden, self.hidden, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(self.hidden, 2, 1))

    def forward(self, x, context, context_seq, wind):
        batch, length, n_nodes, _ = x.shape
        fixed = torch.cat([self.static, self.static.new_ones(n_nodes, 1)], dim=1)
        full = torch.cat([x, fixed.expand(batch, length, -1, -1)], dim=-1)
        channels = full.shape[-1]
        grid = full.new_zeros(batch, length, channels, self.height * self.width)
        grid[..., self.cell] = full.transpose(2, 3)
        grid = grid.reshape(batch, length, channels, self.height, self.width)
        h = grid.new_zeros(batch, self.hidden, self.height, self.width)
        c = h.clone()
        for t in range(length):
            i, f, o, g = self.gates(torch.cat([grid[:, t], h], dim=1)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
        out = self.head(h).flatten(2)[..., self.cell].float()
        return F.softplus(out[:, 0]), out[:, 1], None


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def init_output_bias(model: nn.Module, prepared):
    """Start both heads at the training-period event rate and mean rainfall."""
    target = prepared.samples["train"] + prepared.lead
    valid = np.isfinite(prepared.rain[target])
    rate = float(np.clip(prepared.events[target][valid].mean(), 1e-4, 0.5))
    mean = max(float(prepared.rain[target][valid].mean()), 0.1)
    logit, amount = math.log(rate / (1 - rate)), math.log(math.expm1(mean))
    with torch.no_grad():
        if isinstance(model, ConvLSTMForecaster):
            model.head[-1].bias.copy_(torch.tensor([amount, logit]))
        else:
            model.heads.amount[-1].bias.fill_(amount)
            model.heads.event[-1].bias.fill_(logit)


def build_model(name: str, prepared, graph, row, col, model_cfg: dict) -> nn.Module:
    model = _build(name, prepared, graph, row, col, model_cfg)
    if model_cfg["init_base_rate"]:
        init_output_bias(model, prepared)
    return model


def _build(name: str, prepared, graph, row, col, model_cfg: dict) -> nn.Module:
    spec = SPECS[name]
    n_features = prepared.x.shape[-1]
    if spec.kind == "convlstm":
        return ConvLSTMForecaster(n_features, row, col, prepared.static, model_cfg)

    def make(s: Spec, hidden=None):
        return GraphForecaster(s, n_features, prepared.context.shape[1], prepared.atm_channels,
                               prepared.context_atm, graph, prepared.static, model_cfg, hidden)

    if spec.match_capacity_of:
        # Widen the single shared dynamic model until its size matches the reference model.
        with torch.random.fork_rng(devices=[]):
            target = count_parameters(make(SPECS[spec.match_capacity_of]))
            best = min(range(model_cfg["hidden"], 4 * model_cfg["hidden"] + 1, 2),
                       key=lambda width: abs(count_parameters(make(spec, width)) - target))
        return make(spec, best)
    return make(spec)
