import torch


def save_checkpoint(model, optimizer, iteration, out, **extra):
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration, **extra), out)


def load_checkpoint(src, model, optimizer):
    state = torch.load(src, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["iteration"]
