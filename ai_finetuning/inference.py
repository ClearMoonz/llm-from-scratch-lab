"""Direct autoregressive short answers; no retrieval, canned answers, or refusal gate."""

import torch

from . import SPECIAL, question_prompt


@torch.inference_mode()
def sample_answer(model, tokenizer, question, max_new_tokens=64, temperature=0.0, top_p=0.95, seed=43):
    if max_new_tokens < 1 or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid generation settings")
    prefix = tokenizer.encode(question_prompt(question))
    ids = torch.tensor([prefix], dtype=torch.long)
    rng = torch.Generator().manual_seed(seed)
    answer = []
    eos = tokenizer.byte_to_id[SPECIAL.encode()]
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            logits = model(ids[:, -model.context_length:])[:, -1, :]
            if temperature == 0:
                token = logits.argmax(-1, keepdim=True)
            else:
                probabilities = (logits / temperature).softmax(-1)
                sorted_probs, order = probabilities.sort(descending=True, dim=-1)
                keep = sorted_probs.cumsum(-1) - sorted_probs < top_p
                sorted_probs = sorted_probs * keep
                sorted_probs /= sorted_probs.sum(-1, keepdim=True)
                token = order.gather(-1, torch.multinomial(sorted_probs, 1, generator=rng))
            number = int(token.item())
            if number == eos:
                return {"text": tokenizer.decode(answer).strip(), "tokens": len(answer), "reason": "eos"}
            answer.append(number)
            ids = torch.cat((ids, token), dim=-1)
        return {"text": tokenizer.decode(answer).strip(), "tokens": len(answer), "reason": "length"}
    finally:
        model.train(was_training)
