import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_triu_kernel(x_ptr, y_ptr, out_ptr, M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # x: (M, K) -> take column block n: x[offs_m, offs_n]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    # y: (M, K) -> take row block m: y[offs_m, offs_n]
    y = tl.load(y_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    # out[i, j] = sum_k x[i, k] * y[j, k]  (x @ y^T)
    result = tl.sum(x * tl.trans(y), axis=1)

    # apply triu: zero out where row > col
    triu_mask = offs_m[:, None] <= offs_n[None, :]
    result = tl.where(triu_mask, result, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, einsum_str):
        super().__init__()
        self.einsum_str = einsum_str

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = 32
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _einsum_triu_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
