import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr,
                      M0, H, I, C,
                      BLOCK_I: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_i = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_c = tl.arange(0, BLOCK_C)

    i_mask = offs_i < I
    c_mask = offs_c < C

    base = (pid_m * H + pid_h) * I * C + offs_i[:, None] * C + offs_c[None, :]

    mask = i_mask[:, None] & c_mask[None, :]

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
        I = shape[-2]
        H = shape[-3]
        M0 = x.numel() // (H * I * C)
        x = x.contiguous()
        out = torch.empty((M0, H, I, C // 2), device=x.device, dtype=x.dtype)

        BLOCK_I = min(triton.next_power_of_2(I), 16)
        BLOCK_C = max(triton.next_power_of_2(C), 2)

        grid = (M0, H, triton.cdiv(I, BLOCK_I))
        _relu6_glu_kernel[grid](x, out, M0, H, I, C,
                                BLOCK_I=BLOCK_I, BLOCK_C=BLOCK_C)
        return out.view(shape[:-1] + (C // 2,))
