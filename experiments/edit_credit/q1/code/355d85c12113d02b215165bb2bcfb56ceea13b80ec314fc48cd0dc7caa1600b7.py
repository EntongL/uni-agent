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

    bc = pid_b * C + c                       # (BLOCK_C,) linear channel index

    # LOAD gather offset for x[b, c, l*S + k*D - P]  (NCHW-contiguous):
    #   offset[c, l, k] = bc[c]*L + (l*S - P) + k*D
    # l*S lives ONCE on the l-axis (shape BLOCK_L); k*D on the k-axis (shape BLOCK_K).
    row = (bc * L)[:, None, None] + (l * S - P)[:, None]    # (BLOCK_C, BLOCK_L, 1)
    offs = row + k[None, None, :] * D                        # (BLOCK_C, BLOCK_L, BLOCK_K)

    j = (l * S - P)[:, None] + k[None, :] * D                # (BLOCK_L, BLOCK_K)
    lm = (j >= 0) & (j < L)                                 # (BLOCK_L, BLOCK_K)
    cm = (c < C)[:, None, None]                             # (BLOCK_C, 1, 1)

    x = tl.load(offs, mask=cm & lm[None, :, :], other=float("-inf"))
    x = tl.sqrt(x)
    m = tl.max(x, axis=2)                                   # (BLOCK_C, BLOCK_L)

    # STORE offset for y[b, c, l]  (NCHW-contiguous, channel stride L_out):
    #   offset[c, l] = bc[c]*L_out + l
    om = (c < C)[:, None] & (l < L_out)[None, :]            # (BLOCK_C, BLOCK_L)
    tl.store(Y + (bc * L_out)[:, None] + l[None, :], m, mask=om)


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
