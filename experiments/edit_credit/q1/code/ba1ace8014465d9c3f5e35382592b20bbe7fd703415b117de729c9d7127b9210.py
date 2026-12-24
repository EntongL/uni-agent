import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(x, w)
    diag = tl.sum(tl.where(offs_m[:, None] == offs_n[None, :], acc, 0.0), axis=1)
    result = tl.where(tl.abs(diag) > 0.5, diag, 0.0)
    tl.store(out_ptr + offs_m, result, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 128
        BLOCK_K = 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _linear_diag_hardshrink_kernel[grid](
            x, w, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
