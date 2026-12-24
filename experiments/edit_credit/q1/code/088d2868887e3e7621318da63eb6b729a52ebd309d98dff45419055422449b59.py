import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel_impl(X, Out, stride_m, N, BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs_m = row * BM + tl.arange(0, BM)
    offs_n = col * BN + tl.arange(0, BN)
    x_ptrs = X + offs_m[:, None] * stride_m + offs_n[None, :]
    x = tl.load(x_ptrs)
    x = tl.maximum(x, 0.0)
    keep = offs_m[:, None] >= offs_n[None, :]
    out = tl.where(keep, x, 0.0)
    tl.store(Out + offs_m[:, None] * stride_m + offs_n[None, :], out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        ndim = x.dim()
        if ndim == 2:
            M, N = x.shape
            x2 = x
            out2 = out
            stride_m = N
        else:
            # torch.tril acts on the last two dims per matrix
            L = orig_shape[-1]
            K = orig_shape[-2]
            lead = x.numel() // (K * L)
            x2 = x.reshape(lead * K, L)
            out2 = out.reshape(lead * K, L)
            M = lead * K
            N = L
            stride_m = L
        grid = lambda META: (triton.cdiv(M, META["BM"]), triton.cdiv(N, META["BN"]))
        _relu_tril_kernel_impl[(grid)](x2, out2, stride_m, N, BM=64, BN=64)
        return out
