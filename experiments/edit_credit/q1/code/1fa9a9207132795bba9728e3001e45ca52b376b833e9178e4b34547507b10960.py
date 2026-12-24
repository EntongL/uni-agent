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

    # input row base per l, then add kernel offset k
    row_base = l * S - P                                   # (BLOCK_L,)
    idx = row_base[:, None] + k[None, :] * D               # (BLOCK_L, BLOCK_K)

    # X[b, c, j] -> X + (b*C + c)*L + j
    base = X + (pid_b * C + c)[:, None, None] * L + idx[None, :, :]
    c_mask = (c < C)[:, None, None]
    idx_mask = (idx >= 0) & (idx < L)

    x = tl.load(base, mask=c_mask & idx_mask[None, :, :], other=float("-inf"))
    x = tl.sqrt(x)
    x = tl.where(idx_mask[None, :, :], x, float("-inf"))
    m = tl.max(x, axis=2)

    # Y[b, c, l] -> Y + (b*C + c)*L_out + l
    obase = Y + (pid_b * C + c)[:, None] * L_out + l[None, :]
    tl.store(obase, m, mask=(c < C)[:, None] & (l < L_out)[None, :])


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
