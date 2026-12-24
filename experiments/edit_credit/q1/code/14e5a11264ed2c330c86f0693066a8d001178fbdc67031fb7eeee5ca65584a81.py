import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Y,
                           C, L, L_out,
                           S, P, D,
                           BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    k = tl.arange(0, BLOCK_K)

    # ---- gather raw window x[b, c, l*S + k*D - P]  (NCHW-contiguous) ----
    # contiguous offset = (b*C + c)*L + l*S + (k*D - P)
    #   l*S on the l-axis (shape BLOCK_L); (k*D - P) on the k-axis (shape BLOCK_K).
    #   every + operand shares matching per-axis shapes -> no cross-broadcast.
    base = X + (pid_b * C + c)[:, None, None] * L + (l * S)[:, None]      # (C, L, 1)
    offs = base + (k * D - P)[None, None, :]                             # (C, L, K)

    j = (l * S)[:, None] + (k * D - P)[None, :]                          # (L, K)
    in_mask = (j >= 0) & (j < L)                                         # (L, K)

    x = tl.load(offs, mask=in_mask[None, :, :], other=float("-inf"))     # (C, L, K)

    # max BEFORE sqrt: -inf boundary slots cannot surface; sqrt of a finite max is finite.
    m = tl.max(x, axis=2)                                                # (C, L)
    m = tl.sqrt(m)

    # ---- store y[b, c, l]  (NCHW-contiguous, channel stride L_out) ----
    yoff = Y + (pid_b * C + c)[:, None] * L_out + l[None, :]             # (C, L)
    out_mask = (c < C)[:, None] & (l < L_out)[None, :]                   # (C, L)
    tl.store(yoff, m, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        L_out = (L + 2 * P - D * (K - 1) - 1) // S + 1

        out = torch.empty((B, C, L_out), device=x.device, dtype=x.dtype)

        BLOCK_C = 16
        BLOCK_L = 16
        BLOCK_K = max(1, triton.next_power_of_2(K))

        grid = (B, triton.cdiv(C, BLOCK_C), triton.cdiv(L_out, BLOCK_L))
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            C, L, L_out,
            S, P, D,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K,
        )
        return out
