"""Multi-output orthogonal least squares selection and LoRA-to-RBF fitting.

OLS acts on coordinate-to-factor regression, not on textual QA targets. The
shared latent stays unchanged during initialization. Gaussian centers/widths
stay fixed during later task tuning; latent coordinates and coefficients learn.
"""

import math

import torch
from torch.nn import functional as F

from .adapters import AdaptedLinear


def orthogonal_select(design, targets, count, mandatory=(0,)):
    """Greedily maximize explained output energy after double orthogonalization.

    Each target column is an output. With q a residualized candidate, its score
    is ||q.T @ targets||^2 / ||q||^2. Linear dependence is checked relative to
    the original column norm. Ties are deterministic (first candidate wins).
    """
    design, targets = design.double(), targets.double()
    if design.ndim != 2 or targets.ndim != 2 or design.shape[0] != targets.shape[0]:
        raise ValueError("OLS requires aligned two-dimensional design and targets")
    if not torch.isfinite(design).all() or not torch.isfinite(targets).all():
        raise ValueError("OLS inputs must be finite")
    if not 0 < count <= min(design.shape) or len(set(mandatory)) != len(mandatory):
        raise ValueError("Invalid OLS basis budget")
    if len(mandatory) > count or any(not 0 <= index < design.shape[1] for index in mandatory):
        raise ValueError("Invalid mandatory OLS columns")
    selected, orthogonal, gains = [], [], []
    original_energy = design.square().sum(0)
    for step in range(count):
        residual = design.clone()
        if orthogonal:
            q = torch.stack(orthogonal, dim=1)
            for _ in range(2):
                residual -= q @ (q.T @ residual)
        energy = residual.square().sum(0)
        eligible = energy > original_energy.clamp_min(1e-30) * 1e-18
        eligible[selected] = False
        scores = (residual.T @ targets).square().sum(1) / energy.clamp_min(1e-300)
        scores[~eligible] = -torch.inf
        index = mandatory[step] if step < len(mandatory) else int(scores.argmax())
        if not eligible[index] or not math.isfinite(float(scores[index])):
            raise ValueError("Not enough independent candidate basis functions")
        selected.append(index)
        orthogonal.append(residual[:, index] / energy[index].sqrt())
        gains.append(float(scores[index]))
    return selected, gains


@torch.no_grad()
def fit_factor(generator, target, candidates=31, rcond=1e-6):
    """Select centers and solve Phi C = T using double-precision SVD least squares."""
    if generator.grid.ndim != 2:
        raise ValueError("Construct an OLS adapter to persist selected centers")
    rank, groups, basis_count = generator.coefficients.shape
    centers = basis_count - 1
    if target.shape != (rank, generator.latent.numel()):
        raise ValueError("Teacher factor shape differs from RBF factor")
    if candidates < centers or not 0 < rcond < 1:
        raise ValueError("Invalid candidate count or least-squares tolerance")
    normalized = generator.normalized_latent().double()
    candidate_grid = torch.linspace(-3, 3, candidates, dtype=torch.float64)
    target_groups = target.double().reshape(rank, groups, -1).permute(1, 2, 0)
    reports = []
    for group in range(groups):
        x = normalized[group]
        gaussians = (-((x[:, None] - candidate_grid) / generator.bandwidth).square()).exp()
        design = torch.cat((F.silu(x)[:, None], gaussians), dim=1)
        chosen, gains = orthogonal_select(design, target_groups[group], basis_count)
        selected = candidate_grid[torch.tensor(chosen[1:]) - 1]
        generator.grid[group].copy_(selected.to(generator.grid))
        # Solve the actual float32-generated basis in float64, so diagnostics
        # include the representation used at inference (rather than an ideal Phi).
        actual = generator.design_matrix()[group].double()
        solution = torch.linalg.lstsq(actual, target_groups[group], rcond=rcond, driver="gelsd")
        generator.coefficients[:, group].copy_(solution.solution.T.to(generator.coefficients))
        reports.append({"group": group, "candidate_indices": [index - 1 for index in chosen[1:]],
                        "centers": selected.tolist(), "explained_energy_gains": gains,
                        "numerical_rank": int(solution.rank)})
    actual = generator().double()
    error = float((actual - target.double()).square().sum())
    energy = float(target.double().square().sum())
    return {"squared_error": error, "target_energy": energy,
            "relative_frobenius_error": math.sqrt(error / max(energy, 1e-30)), "groups": reports}


@torch.no_grad()
def initialize_from_lora(model, teacher_state, candidates=31, rcond=1e-6):
    """Transfer teacher A/B factors without changing any frozen base weights."""
    modules = [(name, module) for name, module in model.named_modules() if isinstance(module, AdaptedLinear)]
    expected = {name + suffix for name, _ in modules for suffix in (".A", ".B")}
    if set(teacher_state) != expected or not modules:
        raise ValueError("Teacher adapter targets do not match the RBF model")
    # Validate every factor before mutating any generator.
    for name, module in modules:
        if module.config.method != "genlora" or module.config.basis != "ols":
            raise ValueError("Initialization requires OLS-selected RBF generators")
        out_size, in_size = module.base.weight.shape
        if teacher_state[name + ".A"].shape != (module.config.rank, in_size):
            raise ValueError("Teacher A rank/dimension differs")
        if teacher_state[name + ".B"].shape != (out_size, module.config.rank):
            raise ValueError("Teacher B rank/dimension differs")
    reports = []
    for name, module in modules:
        teacher_a, teacher_b = teacher_state[name + ".A"], teacher_state[name + ".B"]
        a_report = fit_factor(module.A_generator, teacher_a, candidates, rcond)
        b_report = fit_factor(module.B_generator, teacher_b.T, candidates, rcond)
        a, b = module.factors()
        target_update = module.scaling * (teacher_b.double() @ teacher_a.double())
        update = module.scaling * (b.double() @ a.double())
        reports.append({"module": name, "A": a_report, "B": b_report,
                        "update_squared_error": float((update - target_update).square().sum()),
                        "update_target_energy": float(target_update.square().sum())})
    error = sum(report["update_squared_error"] for report in reports)
    energy = sum(report["update_target_energy"] for report in reports)
    return {"algorithm": "multi_output_orthogonal_least_squares_then_svd_lstsq",
            "mandatory_basis": "SiLU", "candidate_gaussians": candidates, "lstsq_rcond": rcond,
            "relative_update_frobenius_error": math.sqrt(error / max(energy, 1e-30)),
            "factor_fitting_is_not_task_loss_minimization": True, "modules": reports}
