"""Autoregressive decoding with temperature and nucleus sampling."""

import torch

from .nn_utils import softmax


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=256, temperature=1.0, top_p=1.0, eos_token_id=None):
    if temperature < 0 or not 0 < top_p <= 1 or max_new_tokens < 0:
        raise ValueError("Invalid generation parameters")
    device = next(model.parameters()).device
    ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=device)
    if ids.ndim != 1 or not len(ids):
        raise ValueError("Provide a nonempty 1D prompt")
    ids = ids.unsqueeze(0)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            logits = model(ids[:, -model.context_length :])[:, -1, :]
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                probabilities = softmax(logits / temperature, dim=-1)
                if top_p < 1:
                    sorted_probs, sorted_ids = probabilities.sort(descending=True, dim=-1)
                    # Keep the token that crosses the threshold and always keep the first.
                    keep = sorted_probs.cumsum(-1) - sorted_probs < top_p
                    sorted_probs = sorted_probs * keep
                    sorted_probs /= sorted_probs.sum(-1, keepdim=True)
                    next_id = sorted_ids.gather(-1, torch.multinomial(sorted_probs, 1))
                else:
                    next_id = torch.multinomial(probabilities, 1)
            ids = torch.cat((ids, next_id), dim=-1)
            if eos_token_id is not None and next_id.item() == eos_token_id:
                break
        return ids[0].tolist()
    finally:
        model.train(was_training)
