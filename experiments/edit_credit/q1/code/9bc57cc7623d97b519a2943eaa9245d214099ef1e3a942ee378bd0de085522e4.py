import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # X, Y are contiguous 2D views of shape [M, N].
    # out[m, n] = relu(x[m, n]) if m >= n else 0
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    val = tl.maximum(x, 0.0)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    val = tl.where(tril_mask, val, 0.0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], val, mask=mask)


def _relu_tril(x2d: torch.Tensor) -> torch.Tensor:
    M, N = x2d.shape
    y = torch.empty_like(x2d)
    BM = 32
    BN = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _relu_tril_kernel[grid](x2d, y, M, N, BM=BM, BN=BN)
    return y


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.tril with default diagonal=0 operates on the last two dims of
        # a 4D tensor [B, C, H, W]; reshape to 2D over (B*C, H) x W.
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        y2d = _relu_tril(x2d)
        return y2d.reshape(orig_shape)
