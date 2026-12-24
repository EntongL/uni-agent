import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(X, S, OUT, M, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M

    x_ptrs = X + offs_m[:, None] * BN + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_m[:, None], other=float("inf"))
    x = tl.abs(x)

    # Load the whole reference set (K <= BK, small).
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    s = tl.load(S + offs_k, mask=mask_k, other=float("inf"))

    # Membership via flat reduction over the last (set) axis: no 3D local buffer.
    eq = (x[:, :, None] == s[None, None, :]).to(tl.int8)
    match = tl.sum(eq, axis=2) > 0

    out_ptrs = OUT + offs_m[:, None] * BN + offs_n[None, :]
    tl.store(out_ptrs, match, mask=mask_m[:, None])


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
        BM = max(1, min(16, triton.next_power_of_2(M)))
        grid = (triton.cdiv(M, BM),)
        _abs_isin_kernel[grid](x, self.isin_input, out, M, K,
                               BM=BM, BN=N, BK=BK)
        return out
