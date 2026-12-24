import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLK_M: tl.constexpr,
    BLK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)

    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)

    x = tl.maximum(x, 0.0)

    keep = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(keep, x, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, x, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _relu_tril(x: torch.Tensor) -> torch.Tensor:
    x2d = x.contiguous().view(-1, x.shape[-1])
    M = x2d.shape[0]
    N = x2d.shape[1]
    out = torch.empty_like(x2d)
    BLK_M = 32
    BLK_N = 32
    grid = (triton.cdiv(M, BLK_M), triton.cdiv(N, BLK_N))
    _relu_tril_kernel[grid](x2d, out, M, N, BLK_M=BLK_M, BLK_N=BLK_N)
    return out.view(x.shape)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _relu_tril(x)
