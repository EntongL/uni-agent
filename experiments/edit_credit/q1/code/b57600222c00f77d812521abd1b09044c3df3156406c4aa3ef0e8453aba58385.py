import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_2d_kernel(X_ptr, OUT_ptr,
                              M, K,
                              BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # Single CTA processes the full MxK squeezed matrix as a 2D tile
    # X is contiguous (1, 1, M, K) so element (m,k) is at linear offset m*K+k
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    mask_2d = (offs_m[:, None] < M) & (offs_k[None, :] < K)

    # Load 2D tile
    vals = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :],
                   mask=mask_2d, other=float('-inf'))

    # Global max over the 2D tile
    max_val = tl.max(vals)

    # Flat row-major index for each element
    flat_idx = (offs_m[:, None] * K + offs_k[None, :]).to(tl.int32)

    # First occurrence of max (minimum flat index where vals == max_val)
    sentinel = (M * K + 1).to(tl.int32)
    candidates = tl.where((vals == max_val) & mask_2d, flat_idx,
                          tl.full((BLOCK_M, BLOCK_K), sentinel, dtype=tl.int32))
    argmax_flat = tl.min(candidates)

    tl.store(OUT_ptr, argmax_flat.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        s0 = x.shape[0]
        s1 = x.shape[1]
        s2 = x.shape[2]
        s3 = x.shape[3]
        sd = self.squeeze_dims
        # Compute M (rows) and K (cols) of squeezed 2D view without loops
        if sd == 0:
            M = s1 * s2
            K = s3
        elif sd == 1:
            M = s0 * s2
            K = s3
        elif sd == 2:
            M = s0 * s1
            K = s3
        else:
            M = s0 * s1 * s2
            K = 1

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_K = triton.next_power_of_2(K)

        out = torch.empty((), dtype=torch.int64, device=x.device)

        _squeeze_argmax_2d_kernel[(1,)](x, out, M, K,
                                         BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
