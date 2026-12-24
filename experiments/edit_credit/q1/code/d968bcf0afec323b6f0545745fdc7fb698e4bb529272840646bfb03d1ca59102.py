import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, OUT, M, N, H, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < H
    mask = mask_m[:, None] & mask_n[None, :]

    x_a_ptr = X + offs_m[:, None] * (2 * H) + offs_n[None, :]
    x_b_ptr = X + offs_m[:, None] * (2 * H) + (H + offs_n)[None, :]

    a = tl.load(x_a_ptr, mask=mask, other=0.0)
    b = tl.load(x_b_ptr, mask=mask, other=0.0)

    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    sig = 1.0 / (1.0 + tl.exp(-b))
    out = a * sig

    out_ptr = OUT + offs_m[:, None] * H + offs_n[None, :]
    tl.store(out_ptr, out, mask=mask)


def _next_pow2(x):
    return max(16, triton.next_power_of_2(x))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        H = x.shape[-1] // 2
        M = x.numel() // (2 * H)
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(H)
        grid = (1, triton.cdiv(H, BLOCK_N))
        _relu6_glu_kernel[grid](x, out, M, 2 * H, H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return out.reshape(x.shape[:-1] + (H,))
