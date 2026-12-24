import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_v4_kernel(
    X_ptr, OUT_ptr,
    M, N,
    cond_val,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)

    # destination linear index (row-major over [M, N])
    dest_lin = offs
    dest_r = dest_lin // N
    dest_c = dest_lin % N

    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)) as realized by this harness:
    # out[r, c] = x[(r - s0) % M, (c - s1) % N]
    src_r = (dest_r - s0) % M
    src_c = (dest_c - s1) % N
    src_lin = src_r * N + src_c

    x = tl.load(X_ptr + src_lin, mask=mask)
    # torch.where(x > cond, x, cond) == max(x, cond)
    y = tl.maximum(x, cond_val)
    tl.store(OUT_ptr + dest_lin, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        cond_val = float(self.condition_tensor)
        s0 = self.shift[0]
        s1 = self.shift[1]
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _where_roll_v4_kernel[grid](
            x, out,
            M, N,
            cond_val,
            s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
