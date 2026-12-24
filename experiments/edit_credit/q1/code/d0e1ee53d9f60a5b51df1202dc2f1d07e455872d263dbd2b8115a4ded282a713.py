import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_logical_not_kernel(P, T, OUT, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    base = offs[:, None]
    rows = base * BLOCK_SIZE
    cols = offs[None, :]
    idx = rows + cols
    mask = idx < numel
    p = tl.load(P + idx, mask=mask, other=0.0)
    t = tl.load(T + idx, mask=mask, other=0.0)
    d = p - t
    sq = d * d
    cum = tl.cumsum(sq, axis=1)
    total = tl.sum(cum, axis=1)
    total = tl.sum(total, axis=0)
    loss = total / numel
    result = (loss == 0.0).to(tl.float32)
    tl.store(OUT, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        numel = predictions.numel()
        BLOCK_SIZE = 1024
        device = predictions.device
        out = torch.empty((), device=device, dtype=torch.float32)
        _mse_logical_not_kernel[(1,)](predictions, targets, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        result = out
        return result
