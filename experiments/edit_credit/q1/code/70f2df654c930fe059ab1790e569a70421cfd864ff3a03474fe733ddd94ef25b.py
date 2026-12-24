import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    C, L, M,
    S, P, D,
    K,
    KK: tl.constexpr,
    CC: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    m0 = pid * BLOCK_M

    offs_m = m0 + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_c = tl.arange(0, CC)
    offs_k = tl.arange(0, KK)
    k_mask = offs_k < K

    base = X + offs_m[:, None, None] * (CC * L)
    # (BLOCK_M, CC, KK): x[m, c, k]
    t_idx = (S * offs_m[:, None, None] - P + D * offs_k[None, None, :]).to(tl.int64)
    t_mask = (t_idx >= 0) & (t_idx < L) & k_mask[None, None, :]
    offs_c_b = offs_c[None, :, None]
    offs_k_b = offs_k[None, None, :]
    x = tl.load(base + offs_c_b * L + t_idx,
                mask=mask_m[:, None, None] & t_mask, other=float("-inf"))
    x = tl.sqrt(x)
    # reduce over c and k
    x = tl.max(x, axis=1)
    x = tl.max(x, axis=1)
    # store x[m, c] -> OUT[m, c, :]; offs_c broadcast gives (BM, CC)
    tl.store(OUT + offs_m[:, None] * CC + offs_c[None, :], x[:, None], mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.K = int(kernel_size)
        self.S = int(stride)
        self.P = int(padding)
        self.D = int(dilation)

    def forward(self, x):
        B, C, L = x.shape
        S = self.S
        P = self.P
        M = (L + 2 * P - self.D * (self.K - 1) - 1) // S + 1
        out = torch.empty((B, C, M), device=x.device, dtype=x.dtype)
        CC = triton.next_power_of_2(max(1, C))
        KK = triton.next_power_of_2(max(1, self.K))
        BLOCK_M = triton.next_power_of_2(max(1, M))
        grid = (B,)
        _sqrt_maxpool1d_kernel[grid](
            x, out, C, L, M,
            S, P, self.D,
            self.K,
            KK=KK, CC=CC, BLOCK_M=BLOCK_M,
        )
        return out
