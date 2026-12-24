import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(X, S, OUT, M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=float("inf"))
    x = tl.abs(x)

    # Load the whole reference set into one 1-D row. Padded slots become +inf so
    # they can never equal a finite abs value.
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    s = tl.load(S + offs_k, mask=mask_k, other=float("inf"))
    s = tl.where(mask_k, s, float("inf"))  # shape [BK]

    # 2-D membership compare [BM,BN] vs [1,BK] -> [BM,BK]; reduce over K.
    eq = x[:, :, None] == s[None, :]
    match = tl.max(eq, axis=2)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, match, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.isin_input.numel()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BK = triton.next_power_of_2(max(1, K))
        BM = 8
        BN = 8
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _abs_isin_kernel[grid](x, self.isin_input, out, M, N, K,
                               BM=BM, BN=BN, BK=BK)
        return out
