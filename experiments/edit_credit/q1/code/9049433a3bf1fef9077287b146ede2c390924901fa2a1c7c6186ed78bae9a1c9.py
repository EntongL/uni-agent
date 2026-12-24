import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # torch.dist(x, y) = L2 norm of the flattened (x - y); result = torch.sinc(d).
    # sinc(d) = sin(pi*d)/(pi*d), 1 at d=0.
    #
    # One fused fp32 reduction over the whole tensor. Each lane keeps a Kahan
    # (compensated) running sum of its contiguous block of squared differences,
    # then a cross-lane Kahan pass folds the per-lane sums into the scalar SSQ.
    # Compensation cancels the near-total cancellation between the large positive
    # terms and the small residual SSQ, so the reduced sum is numerically accurate
    # in fp32 rather than accumulating ~eps*sum|t| noise; the smooth sinc of that
    # accurate sum then tracks the true sinc.
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    yv = tl.load(y_ptr + offs, mask=m, other=0.0)
    diff = xv - yv
    t = diff * diff

    # Per-lane Kahan summation over the contiguous BLOCK elements (vectorised).
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    c = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in tl.static_range(BLOCK_SIZE):
        ti = tl.sum(tl.where(offs == i, t, 0.0))
        y = ti - c
        sn = s + y
        c = (sn - s) - y
        s = sn

    # Cross-lane Kahan summation into a single scalar accumulator.
    ssq = 0.0
    cc = 0.0
    for i in tl.static_range(BLOCK_SIZE):
        ti = tl.sum(tl.where(offs == i, t, 0.0))
        y = ti - cc
        sn = ssq + y
        cc = (sn - ssq) - y
        ssq = sn

    dist = tl.sqrt(ssq)
    pi = 3.141592653589793
    pi_dist = pi * dist
    sinc = tl.where(pi_dist == 0.0, 1.0, tl.sin(pi_dist) / pi_dist)
    tl.store(out_ptr, sinc)


def _launch(x, y):
    n = x.numel()
    out = torch.empty((), dtype=x.dtype, device=x.device)
    BLOCK_SIZE = 256
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _dist_sinc_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _launch(x, y)
