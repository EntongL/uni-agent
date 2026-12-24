import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr,
                      M, H, C,
                      BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_c = tl.arange(0, BLOCK_C)

    m_mask = offs_m < M
    h_mask = offs_h < H
    c_mask = offs_c < C

    base = offs_m[:, None, None] * H * C + offs_h[None, :, None] * C + offs_c[None, None, :]

    mask = (m_mask[:, None, None] & h_mask[None, :, None] & c_mask[None, None, :])

    x1 = tl.load(x_ptr + base, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + base + C // 2, mask=mask, other=0.0)

    x1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
    x2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)

    sig = 1.0 / (1.0 + tl.exp(-x2))
    out = x1 * sig

    tl.store(out_ptr + base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        C = shape[-1]
        H = shape[-2]
        M = x.numel() // (H * C)
        x = x.contiguous()
        out = torch.empty((M, H, C // 2), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_H = 8
        BLOCK_C = max(triton.next_power_of_2(C), 2)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
        _relu6_glu_kernel[grid](x, out, M, H, C,
                                BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C)
        return out.view(shape[:-1] + (C // 2,))
