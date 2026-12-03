"""Token-weighted full-data gradients and Euclidean steepest descent."""

import math

import torch

from .data import answer_loss, make_batch


def full_batches(rows, micro_batch_size, pad_id):
    if micro_batch_size < 1:
        raise ValueError("Micro batch size must be positive")
    batches = []
    for start in range(0, len(rows), micro_batch_size):
        x, y = make_batch(rows, range(start, min(start + micro_batch_size, len(rows))), pad_id)
        batches.append((x, y, int((y != -100).sum())))
    if not batches or any(count < 1 for _, _, count in batches):
        raise ValueError("Every batch needs supervised answer tokens")
    return batches


def full_objective(model, batches, backward=False):
    """Mean over ALL supervised tokens, not an unweighted mean of batch means."""
    total_tokens = sum(count for _, _, count in batches)
    if backward:
        model.zero_grad(set_to_none=True)
    total_loss = 0.0
    with torch.set_grad_enabled(backward):
        for x, y, count in batches:
            loss = answer_loss(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite full-data answer loss")
            weight = count / total_tokens
            if backward:
                (loss * weight).backward()
            total_loss += float(loss.detach()) * weight
    return total_loss


class LineSearchFailure(RuntimeError):
    pass


def steepest_step(parameters, objective, value, initial_step=1.0, shrink=0.5,
                  armijo=1e-4, max_trials=30):
    """Use exactly -gradient, accepting only an Armijo sufficient decrease.

    The caller computes the full gradient at the current parameters. Trial
    points always start from the same snapshot. Rejected/failed trials leave
    neither changed weights nor optimizer state behind. There is no momentum,
    clipping, weight decay, adaptive preconditioning, or mini-batch estimate.
    """
    if (not math.isfinite(value) or not math.isfinite(initial_step) or initial_step <= 0
            or not 0 < shrink < 1 or not 0 < armijo < 0.5 or max_trials < 1):
        raise ValueError("Invalid line-search settings")
    parameters = list(parameters)
    if not parameters or any(parameter.grad is None for parameter in parameters):
        raise ValueError("Compute all trainable gradients before line search")
    gradients = [parameter.grad.detach().clone() for parameter in parameters]
    if any(not torch.isfinite(gradient).all() for gradient in gradients):
        raise FloatingPointError("Non-finite full-data gradient")
    norm_squared = sum(float(gradient.double().square().sum()) for gradient in gradients)
    if norm_squared == 0:
        return {"loss_after": value, "step_size": 0.0, "trials": 0,
                "gradient_norm": 0.0, "accepted": False, "reason": "zero_gradient"}
    snapshots = [parameter.detach().clone() for parameter in parameters]
    step_size, accepted = initial_step, False
    try:
        for trial in range(1, max_trials + 1):
            with torch.no_grad():
                for parameter, initial, gradient in zip(parameters, snapshots, gradients, strict=True):
                    parameter.copy_(initial).add_(gradient, alpha=-step_size)
            try:
                candidate = float(objective())
            except FloatingPointError:
                candidate = float("inf")
            if math.isfinite(candidate) and candidate <= value - armijo * step_size * norm_squared:
                accepted = True
                return {"loss_after": candidate, "step_size": step_size, "trials": trial,
                        "gradient_norm": math.sqrt(norm_squared), "accepted": True, "reason": "armijo"}
            step_size *= shrink
        raise LineSearchFailure(f"No Armijo decrease in {max_trials} trials; parameters restored")
    finally:
        if not accepted:
            with torch.no_grad():
                for parameter, initial in zip(parameters, snapshots, strict=True):
                    parameter.copy_(initial)
