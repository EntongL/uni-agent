import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr,
    out_ptr,
    B, C, L_in, L_out,
    KS, S, P, D,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    base = x_ptr + pid_b * (C * L_in)

    m = tl.full((BLOCK_C, BLOCK_L), float("-inf"), dtype=tl.float32)

    for k in tl.static_range(KS):
        pos = offs_l * S + k * D - P
        ok = (pos >= 0) & (pos < L_in)
        xp = base + offs_c[:, None] * L_in + pos[None, :]
        xv = tl.load(xp, mask=ok[None, :], other=float("-inf"))
        m = tl.maximum(m, xv)

    m = tl.sqrt(m)

    op = out_ptr + pid_b * (C * L_out)
    out_pos = offs_l
    omask = (offs_c[:, None] < C) & (out_pos[None, :] < L_out)
    tl.store(op + offs_c[:, None] * L_out + out_pos[None, :], m, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L_in = x.shape
        KS = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        L_out = (L_in + 2 * P - (KS - 1) * D - 1) // S + 1

        out = torch.empty((B, C, L_out), device=x.device, dtype=x.dtype)

        BLOCK_C = 8
        BLOCK_L = 16
        BLOCK_K = KS

        grid = (
            B,
            triton.cdiv(L_out, BLOCK_L),
            triton.cdiv(C, BLOCK_C),
        )
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L_in, L_out, KS, S, P, D,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K,
        )
        return out
