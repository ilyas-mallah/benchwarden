import torch


def torch_softmax(logits):
    return torch.softmax(logits, dim=-1)


def stable_softmax(logits):
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    e = shifted.exp()
    return e / e.sum(dim=-1, keepdim=True)


def naive_softmax(logits):
    e = logits.exp()
    return e / e.sum(dim=-1, keepdim=True)
