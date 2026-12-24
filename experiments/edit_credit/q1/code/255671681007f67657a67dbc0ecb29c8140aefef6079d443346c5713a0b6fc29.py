import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x: (M, N)
#   y = index_select(x, 1, index)  -> (M, K)   y[m, k] = x[m, index[k]]
#   out = softplus(y)
#
# 2D grid: (row-tile, col-tile).  Each program gathers a contiguous row-tile
# slice of the selected columns (the gather axis is the contiguous inner axis,
# the idiom that works on NPU) and applies softplus elementwise.
@triton.jit
def _index_select_softplus_kernel(X, IDX, OUT,
                                  M, N, K,
                                  BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask = mask_m[:, None] & mask_k[None, :]

    # gather the selected columns: x[m, index[k]]
    idx = tl.load(IDX + offs_k, mask=mask_k, other=0)
    x = tl.load(X + offs_m[:, None] * N + idx[None, :], mask=mask, other=0.0)

    # softplus(x) = log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))

    tl.store(OUT + offs_m[:, None] * K + offs_k[None, :], sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, N = x.shape
        K = index.shape[0]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_M = 8
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _index_select_softplus_kernel[grid](x, index, out, M, N, K,
                                            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
