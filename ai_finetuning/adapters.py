"""LoRA and grouped fixed-grid RBF factor generators for A1 custom Linear layers."""

import copy
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdapterConfig:
    method: str = "lora"
    rank: int = 8
    groups: int = 2
    centers: int = 15
    alpha: float = 8.0
    targets: str = "qkv"
    basis: str = "fixed"


class FactorGenerator(nn.Module):
    """One shared latent per factor; independent coefficients per rank and group."""

    def __init__(self, dimension, rank, groups, centers, zero_output=False, selected_centers=False):
        super().__init__()
        if groups < 1 or dimension % groups or dimension // groups < 2 or centers < 2:
            raise ValueError("Use divisible groups with at least two coordinates and two centers")
        self.groups = groups
        self.rank = rank
        self.latent = nn.Parameter(torch.empty(dimension))
        nn.init.kaiming_uniform_(self.latent.unsqueeze(0), a=0)
        self.coefficients = nn.Parameter(torch.empty(rank, groups, centers + 1))
        if zero_output:
            nn.init.zeros_(self.coefficients)
        else:
            nn.init.normal_(self.coefficients, std=1 / math.sqrt(dimension // groups))
        grid = torch.linspace(-3, 3, centers)
        if selected_centers:
            grid = grid.expand(groups, -1).clone()
        # Selected centers are model state. Legacy fixed grids remain implicit,
        # so previously saved adapters/resume checkpoints still load strictly.
        self.register_buffer("grid", grid, persistent=selected_centers)
        self.bandwidth = 6 / (centers - 1)

    def normalized_latent(self):
        latent = self.latent.reshape(self.groups, -1)
        return (latent - latent.mean(-1, keepdim=True)) / (latent.std(-1, correction=0, keepdim=True) + 1e-6)

    def design_matrix(self):
        normalized = self.normalized_latent()
        grid = self.grid.unsqueeze(1) if self.grid.ndim == 2 else self.grid
        rbf = (-((normalized.unsqueeze(-1) - grid) / self.bandwidth).square()).exp()
        return torch.cat((F.silu(normalized).unsqueeze(-1), rbf), dim=-1)

    def forward(self):
        return torch.einsum("gdk,rgk->rgd", self.design_matrix(), self.coefficients).reshape(self.rank, -1)


class AdaptedLinear(nn.Module):
    def __init__(self, base, config):
        super().__init__()
        if config.rank < 1 or not math.isfinite(config.alpha) or config.alpha <= 0 or config.method not in ("lora", "genlora"):
            raise ValueError("Invalid adapter configuration")
        if config.basis not in ("fixed", "ols") or (config.basis == "ols" and config.method != "genlora"):
            raise ValueError("OLS-selected bases require a genlora adapter")
        self.base = base
        self.base.weight.requires_grad_(False)
        out_size, in_size = base.weight.shape
        self.config = config
        self.scaling = config.alpha / config.rank
        if config.method == "lora":
            self.A = nn.Parameter(torch.empty(config.rank, in_size))
            self.B = nn.Parameter(torch.zeros(out_size, config.rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        else:
            self.A_generator = FactorGenerator(in_size, config.rank, config.groups, config.centers,
                                              selected_centers=config.basis == "ols")
            self.B_generator = FactorGenerator(out_size, config.rank, config.groups, config.centers, zero_output=True,
                                              selected_centers=config.basis == "ols")

    def factors(self):
        if self.config.method == "lora":
            return self.A, self.B
        return self.A_generator(), self.B_generator().T

    def forward(self, x):
        A, B = self.factors()
        return self.base(x) + self.scaling * ((x @ A.T) @ B.T)


def attach_adapters(model, config):
    if config.targets not in ("qkv", "all"):
        raise ValueError("Adapter targets must be qkv or all")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    names = []
    for index, layer in enumerate(model.layers):
        for name in (("q_proj", "k_proj", "v_proj", "output_proj") if config.targets == "all"
                     else ("q_proj", "k_proj", "v_proj")):
            setattr(layer.attn, name, AdaptedLinear(getattr(layer.attn, name), config))
            names.append(f"layers.{index}.attn.{name}")
        if config.targets == "all":
            for name in ("w1", "w2", "w3"):
                if hasattr(layer.ffn, name):
                    setattr(layer.ffn, name, AdaptedLinear(getattr(layer.ffn, name), config))
                    names.append(f"layers.{index}.ffn.{name}")
    if config.targets == "all":
        model.lm_head = AdaptedLinear(model.lm_head, config)
        names.append("lm_head")
    serialized = asdict(config)
    if config.basis == "fixed":
        serialized.pop("basis")  # Preserve the configuration of legacy runs.
    return {"config": serialized, "targets": names}


@torch.no_grad()
def merged_model(model):
    """Return a standalone TransformerLM, leaving the trainable adapter intact."""
    merged = copy.deepcopy(model)
    for module in list(merged.modules()):
        for name, adapted in list(module.named_children()):
            if isinstance(adapted, AdaptedLinear):
                A, B = adapted.factors()
                adapted.base.weight.add_(adapted.scaling * (B @ A))
                setattr(module, name, adapted.base)
    return merged


def adapter_state(model):
    state = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    for name, module in model.named_modules():
        if isinstance(module, FactorGenerator) and module.grid.ndim == 2:
            state[name + ".grid"] = module.grid.detach().cpu().clone()
    return state
