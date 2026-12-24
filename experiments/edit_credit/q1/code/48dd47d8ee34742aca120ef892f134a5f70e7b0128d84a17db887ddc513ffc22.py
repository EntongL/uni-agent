import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, OUT, H, M, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < H

    a = tl.load(X + pid_m * (2 * H) + offs_n, mask=mask_n, other=0.0)
    b = tl.load(X + pid_m * (2 * H) + H + offs_n, mask=mask_n, other=0.0)

    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    sig = 1.0 / (1.0 + tl.exp(-b))
    out = a * sig

    tl.store(OUT + pid_m * H + offs_n, out, mask=mask_n)


def _next_pow2(x):
    return max(16, triton.next_power_of_2(x))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[-1] // 2
        M = x.numel() // (2 * H)
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BLOCK_N = _next_pow2(H)
        grid = (M, H // BLOCK_N)
        _relu6_glu_kernel[grid](x, out, H, M, BLOCK_N=BLOCK_N)

        return out.reshape(x.shape[:-1] + (H,))
