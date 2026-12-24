import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_reduce_kernel(Xp, Yp, OUTp, n_elements, BLOCK_SIZE: tl.constexpr):
    """Reduce BCEWithLogitsLoss element terms (sum) over a flattened 1D view.

    term_i = max(z,0) - z*t + log(1 + exp(-|z|))
    Uses atomic_add into OUTp[0] (initialized to 0).
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    z = tl.load(Xp + offs, mask=mask)
    t = tl.load(Yp + offs, mask=mask)
    absz = tl.abs(z)
    # log(1 + exp(-|z|)) == softplus(-z) stable form
    log_term = tl.log(1.0 + tl.exp(-absz))
    term = tl.maximum(z, 0.0) - z * t + log_term
    term = tl.where(mask, term, 0.0)
    s = tl.sum(term, 0)
    tl.atomic_add(OUTp, s)


@triton.jit
def _mean_logical_not_kernel(SUMp, OUTp, n_elements, mean_div, zero_is_one):
    """out = logical_not(mean); logical_not(float x) -> 1.0 if x==0 else 0.0 (float dtype)."""
    s = tl.load(SUMp)
    mean = s * mean_div
    # logical_not on float: result float, 1.0 where operand == 0 else 0.0
    res = tl.where(mean == 0.0, 1.0, 0.0)
    tl.store(OUTp, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = logits
        y = targets
        # Work on a contiguous flattened float32 view for stable pointer arithmetic.
        xf = x.detach().to(torch.float32).reshape(-1)
        yf = y.detach().to(torch.float32).reshape(-1)
        n = xf.numel()

        dev = xf.device
        sumbuf = torch.zeros(1, dtype=torch.float32, device=dev)
        outbuf = torch.empty((), dtype=torch.float32, device=dev)

        BLOCK_SIZE = 128
        nprog = triton.cdiv(n, BLOCK_SIZE)
        _bce_reduce_kernel[(nprog,)](xf, yf, sumbuf, n, BLOCK_SIZE=BLOCK_SIZE)

        mean_div = 1.0 / float(n)
        _mean_logical_not_kernel[(1,)](sumbuf, outbuf, n, mean_div, 1.0)

        return outbuf


def get_inputs():
    logits_tensor = torch.randn(64, 10)
    targets_tensor = torch.randn(64, 10)
    return [logits_tensor, targets_tensor]


def get_init_inputs():
    return []
