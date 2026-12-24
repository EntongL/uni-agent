import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bceloss_logicalnot_kernel(Xp, Yp, OUTp, n_elements, mean_div, BLOCK_SIZE: tl.constexpr):
    """Single-program fused kernel.

    Computes BCEWithLogitsLoss(reduction='mean') over flattened (z,t) pairs and
    stores logical_not(mean) as a float32 scalar (1.0 if mean==0 else 0.0).

    term_i = max(z,0) - z*t + log(1 + exp(-|z|))
    """
    _pid = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total = 0.0
    base = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, n_elements, BLOCK_SIZE):
        offs = start + base
        mask = offs < n_elements
        z = tl.load(Xp + offs, mask=mask, other=0.0)
        t = tl.load(Yp + offs, mask=mask, other=0.0)
        absz = tl.abs(z)
        log_term = tl.log(1.0 + tl.exp(-absz))
        term = tl.maximum(z, 0.0) - z * t + log_term
        term = tl.where(mask, term, 0.0)
        total += tl.sum(term, 0)
    mean = total * mean_div
    # logical_not on float scalar: 1.0 where operand == 0 else 0.0, float dtype
    res = tl.where(mean == 0.0, 1.0, 0.0)
    tl.store(OUTp, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        xf = logits.reshape(-1)
        yf = targets.reshape(-1)
        n = xf.numel()

        outbuf = torch.empty((), dtype=xf.dtype, device=xf.device)

        BLOCK_SIZE = 128
        mean_div = 1.0 / float(n)
        _bceloss_logicalnot_kernel[(1,)](xf, yf, outbuf, n, mean_div, BLOCK_SIZE=BLOCK_SIZE)

        return outbuf


def get_inputs():
    logits_tensor = torch.randn(64, 10)
    targets_tensor = torch.randn(64, 10)
    return [logits_tensor, targets_tensor]


def get_init_inputs():
    return []
