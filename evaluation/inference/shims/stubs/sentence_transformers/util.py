from __future__ import annotations

import torch
import torch.nn.functional as F


def cos_sim(a, b):
    if not torch.is_tensor(a):
        a = torch.tensor(a)
    if not torch.is_tensor(b):
        b = torch.tensor(b)
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    a = F.normalize(a.float(), p=2, dim=-1)
    b = F.normalize(b.float(), p=2, dim=-1)
    return torch.mm(a, b.transpose(0, 1))
