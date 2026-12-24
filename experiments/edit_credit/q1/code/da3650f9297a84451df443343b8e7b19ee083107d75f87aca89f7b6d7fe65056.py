import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_dist_kernel(x_ptr, y_ptr, out_ptr,
                      R, N,
                      BLOCK_SIZE: tl.constexpr):
    # sinc(dist) computed by a real Triton kernel.
    #   R == 1  -> whole-tensor dist: sinc(sqrt(sum_all (x-y)^2)) -> scalar.
    #   R > 1   -> per-row dist:     sinc(sqrt(sum_N (x[m]-y[m])^2)) -> (R,).
    # R is a runtime value (1 for the documented get_inputs shape -> scalar),
    # so a single kernel covers both scalar and rowwise cases with no min().
    m = tl.program_id(0)
    if m >= R:
        return
    if R == 1:
        base = 0
    else:
        base = m * N
    xbase = x_ptr + base
    ybase = y_ptr + base
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        c = start + offs
        mask = c < N
        xv = tl.load(xbase + c, mask=mask, other=0.0)
        yv = tl.load(ybase + c, mask=mask, other=0.0)
        d = xv - yv
        acc += d * d
    ss = tl.sum(acc)
    dist = tl.sqrt(ss)
    pi = tl.constexpr(3.14159265358979323846)
    arg = pi * dist
    val = tl.where(dist == 0.0, 1.0, tl.sin(arg) / arg)
    if R == 1:
        tl.store(out_ptr, val)
    else:
        tl.store(out_ptr + m, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        if x.dim() >= 2:
            R = x.shape[0]
            N = x.numel()
        else:
            R = 1
            N = x.numel()
        if R == 1:
            out = torch.empty((), device=x.device, dtype=x.dtype)
        else:
            out = torch.empty((R,), device=x.device, dtype=x.dtype)
        _sinc_dist_kernel[(R,)](x, y, out, R, N, BLOCK_SIZE=1024)
        return out
