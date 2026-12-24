import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_1d_stride_kernel(
    X_ptr, OUT_ptr,
    M, N,
    xs0, xs1,
    os0, os1,
    cond_val,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)

    # destination row / col from the linear index (row-major over [M, N])
    r = offs // N
    c = offs - r * N

    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    # out[r, c] = x[(r + s0) % M, (c + s1) % N]
    src_r = (r + s0) % M
    src_c = (c + s1) % N

    # index x directly through its own (possibly non-contiguous) strides
    x = tl.load(X_ptr + src_r * xs0 + src_c * xs1, mask=mask)
    # torch.where(x > cond, x, cond) == max(x, cond)
    y = tl.maximum(x, cond_val)
    tl.store(OUT_ptr + r * os0 + c * os1, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        cond_val = float(self.condition_tensor)
        s0 = self.shift[0]
        s1 = self.shift[1]
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _where_roll_1d_stride_kernel[grid](
            x, out,
            M, N,
            x.stride(0), x.stride(1),
            out.stride(0), out.stride(1),
            cond_val,
            s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
