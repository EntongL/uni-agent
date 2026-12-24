import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, set_ptr, out_ptr,
                     M, K,
                     sxm, sxk,
                     BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    k_mask = offs_k < K

    # load x tile (BLOCK_M, BLOCK_K) using explicit strides, apply abs
    x = tl.load(x_ptr + offs_m[:, None] * sxm + offs_k[None, :] * sxk,
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    x = tl.abs(x)

    # membership: out[m,k] = OR over set index s of (x[m,k] == set[s])
    # loop over the set element-by-element (scalar s) so the only
    # materialized intermediate stays at (BLOCK_M, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int1)
    for s in range(0, K):
        sv = tl.load(set_ptr + s)
        acc = acc | (x == sv)

    res = acc.to(tl.int1)
    tl.store(out_ptr + offs_m[:, None] * K + offs_k[None, :], res,
             mask=m_mask[:, None] & k_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M = x.shape[0]
        K = x.shape[1]
        sxm = x.stride(0)
        sxk = x.stride(1)
        isin_flat = self.isin_input.reshape(-1)

        out = torch.empty((M, K), dtype=torch.bool, device=x.device)

        BLOCK_M = 64
        BLOCK_K = max(64, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BLOCK_M),)
        _abs_isin_kernel[grid](x, isin_flat, out, M, K, sxm, sxk,
                               BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)

        return out
