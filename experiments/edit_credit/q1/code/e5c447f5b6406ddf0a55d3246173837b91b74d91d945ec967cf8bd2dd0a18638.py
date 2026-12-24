import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(
    x_ptr,
    out_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N + offs
    x = tl.load(base, mask=mask, other=0.0)

    # L2 norm over dim=1 (matches F.normalize with p=2.0, dim=1)
    ss = tl.sum(x * x, axis=0)
    norm = tl.sqrt(ss)
    inv = tl.where(norm > eps, 1.0 / norm, 0.0)
    xn = x * inv

    # argmin over dim=1 with first-index tie-breaking (torch.argmin semantics)
    m = tl.min(xn, axis=0)
    eq = (xn == m) & mask
    first = tl.min(tl.where(eq, offs, N), axis=0)

    tl.store(out_ptr + row, first.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty((R,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _norm_argmin_kernel[(R,)](
            x, out, N, 1e-12, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
