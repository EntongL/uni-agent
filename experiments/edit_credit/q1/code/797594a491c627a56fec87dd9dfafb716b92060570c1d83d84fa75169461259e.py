import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_logistic_not_kernel(X, U, OUT, NF, N, BLOCK_SIZE: tl.constexpr):
    # Reduce BCEWithLogitsLoss (mean reduction) over all N elements, then logical_not.
    # X, U are treated as flattened contiguous 1D of size N.
    acc = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        u = tl.load(U + offs, mask=mask, other=0.0)
        ax = tl.abs(x)
        # stable BCE-with-logits element: max(x,0) - x*u + log(1 + exp(-|x|))
        term = tl.maximum(x, 0.0) - x * u + tl.log(1.0 + tl.exp(-ax))
        acc += tl.sum(tl.where(mask, term, 0.0))
    mean = acc * (1.0 / NF)
    # torch.logical_not on a float scalar == (value == 0)
    res = (mean == 0.0)
    tl.store(OUT, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        dev = logits.device
        x = logits.contiguous()
        u = targets.contiguous()
        N = x.numel()
        NF = float(N)
        out = torch.empty((), dtype=torch.bool, device=dev)
        BLOCK_SIZE = 128
        # single program reduces the whole (small) tensor
        _bce_logistic_not_kernel[(1,)](x, u, out, NF, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    logits_tensor = torch.randn(64, 10)
    targets_tensor = torch.randn(64, 10)
    return [logits_tensor, targets_tensor]


def get_init_inputs():
    return []
