import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_addcmul_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x_base = x_ptr + row * N
    x = tl.load(x_base + cols, mask=mask, other=0.0)

    # L2 norm over the row (last dim)
    sq_sum = tl.sum(x * x, axis=0)
    norm = tl.sqrt(sq_sum)
    # avoid div by zero
    norm = tl.where(norm == 0.0, 1.0, norm)
    x_norm = x / norm

    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)

    res = b + x_norm * w

    out_base = out_ptr + row * N
    tl.store(out_base + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, weight, bias):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_addcmul_kernel[(M,)](
            x, weight, bias, out,
            M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
