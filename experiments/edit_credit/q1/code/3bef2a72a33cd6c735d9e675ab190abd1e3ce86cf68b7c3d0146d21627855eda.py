import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_kernel(logits_ptr, targets_ptr, loss_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    y = tl.load(targets_ptr + offs, mask=mask, other=0.0)
    z = tl.maximum(x, 0.0)
    e = tl.exp(-tl.abs(x))
    loss = z + tl.log(e + 1.0) - y * x
    mean = tl.sum(loss, axis=0) / N
    tl.store(loss_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        N = logits.numel()
        out = torch.empty(1, dtype=logits.dtype, device=logits.device)
        BLOCK_SIZE = 2048
        _bce_mean_kernel[(1,)](logits, targets, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return float(out.item())


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
