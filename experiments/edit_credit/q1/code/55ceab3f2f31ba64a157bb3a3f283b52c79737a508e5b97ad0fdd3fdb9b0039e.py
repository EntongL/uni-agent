import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     H, W, C,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    # x shape (N, C, H, W); contiguous.  prod over C in float32.
    acc = tl.full((BLOCK_H, BLOCK_W), 1.0, dtype=tl.float32)
    for c in range(C):
        offs_h = pid_hw * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_w = tl.arange(0, BLOCK_W)
        offs = offs_h[:, None] * W + offs_w[None, :]
        m = (offs_h[:, None] < H) & (offs_w[None, :] < W)
        ptrs = x_ptr + (pid_n * C + c) * H * W + offs
        vals = tl.load(ptrs, mask=m, other=0.0)
        vals = tl.where(m, vals, 1.0)
        acc = acc * vals

    offs_h = pid_hw * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs = offs_h[:, None] * W + offs_w[None, :]
    m = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    # prod value cast to int32, then XORed (int32) with the corresponding int32
    # of the other float, and interpreted back as float32 (bitwise identity).
    a = acc.to(tl.int32)
    other_i = other_ptr.to(tl.pointer_type(tl.int32))
    other_vals = tl.load(other_i + offs, mask=m, other=0)
    res = (a ^ other_vals).to(tl.float32)

    out_offs = (pid_n * H + offs_h[:, None]) * W + offs_w[None, :]
    tl.store(out_ptr + out_offs, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.N = input_shape[0]
        self.C = input_shape[1]
        self.H = input_shape[2]
        self.W = input_shape[3]

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, 1, H, W), dtype=torch.float32, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N, triton.cdiv(H, BLOCK_H) * triton.cdiv(W, BLOCK_W))
        _prod_xor_kernel[grid](
            x, self.other, out,
            H, W, C,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
