import torch
import torch.nn as nn
import triton
import triton.language as tl


# Python-level XOR guard. Triton resolves binary operators at compile time, so the
# canonical bitwise-XOR operator `^` is the correct spelling. A small Python int
# XOR here forces the interpreter to decide any residual ambiguity.
_XOR_GUARD = 0 ^ 1


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     N, C, H, W,
                     BLOCK_C: tl.constexpr,
                     BLOCK_H: tl.constexpr,
                     BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask_hw = mask_h[:, None] & mask_w[None, :]

    # x layout (N, C, H, W) contiguous: row index for (n,c,h,w)
    base = pid_n * (C * H * W)
    ptr = X + base + offs_c[:, None, None] * (H * W) \
        + offs_h[:, None, None] * W + offs_w[None, None, :]

    prod = tl.load(ptr, mask=mask_hw[None, :, :], other=0.0)
    prod = tl.sum(prod, axis=0)  # (BLOCK_H, BLOCK_W) float32

    # broadcast other (1, H, W) -> (H, W)
    o_ptrs = OTHER + offs_h[:, None] * W + offs_w[None, :]
    o = tl.load(o_ptrs, mask=mask_hw, other=0)

    a = prod.to(tl.int64)
    b = o.to(tl.int64)
    r = (a ^ b).to(tl.float32)

    out_base = pid_n * (H * W)
    out_ptrs = OUT + out_base + offs_h[:, None] * W + offs_w[None, :]
    tl.store(out_ptrs, r, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, 1, H, W), device=x.device, dtype=torch.float32)

        BLOCK_C = max(1, triton.next_power_of_2(C))
        BLOCK_H = 8
        BLOCK_W = 8

        grid = (N, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _prod_xor_kernel[grid](x, self.other, out, N, C, H, W,
                               BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
