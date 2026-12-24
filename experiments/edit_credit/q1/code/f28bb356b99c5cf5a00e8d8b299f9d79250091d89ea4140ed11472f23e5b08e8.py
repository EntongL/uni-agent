import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_last2_k1_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # X, Y contiguous 2D views of shape [M, N] where M = B*C*H (flattened
    # leading dims), N = W (last dim).  Per (b, c) plane this applies, over the
    # last two dims, relu then a lower-triangular mask with diagonal = +1:
    #   out[m, n] = relu(x[m, n]) if m >= n + 1 else 0.0
    # i.e. out[m, n] = x[m, n] if (m >= n + 1 and x[m, n] > 0) else 0.0
    base = tl.program_id(0) * M * N
    offs_m = tl.program_id(1) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(2) * BN + tl.arange(0, BN)
    row_mask = offs_m[:, None] < M
    col_mask = offs_n[None, :] < N
    mask = row_mask & col_mask
    x = tl.load(X + base + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    val = tl.maximum(x, 0.0)
    tril_mask = offs_m[:, None] >= offs_n[None, :] + 1
    val = tl.where(tril_mask, val, 0.0)
    tl.store(Y + base + offs_m[:, None] * N + offs_n[None, :], val, mask=mask)


def _relu_tril_last2_k1(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    M = x.numel() // N
    x2d = x.reshape(-1, N)
    y2d = torch.empty_like(x2d)
    BM = 16
    BN = 16
    grid = (x2d.shape[0] // M, triton.cdiv(M, BM), triton.cdiv(N, BN))
    _relu_tril_last2_k1_kernel[grid](x2d, y2d, M, N, BM=BM, BN=BN)
    return y2d.reshape(orig_shape)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _relu_tril_last2_k1(x)
