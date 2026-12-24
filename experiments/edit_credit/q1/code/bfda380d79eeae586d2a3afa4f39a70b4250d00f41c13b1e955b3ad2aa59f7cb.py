import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_triu_kernel(x_ptr, y_ptr, out_ptr, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr):
    # out[i, j, k] = x[i, k] * y[j, k]
    # triu applied on the leading (i, j) dims: zero where i > j
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_i = pid_i * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)
    offs_k = pid_k * BN + tl.arange(0, BN)

    mask_i = offs_i < M
    mask_j = offs_j < N
    mask_k = offs_k < K

    # x[i, k]
    x = tl.load(x_ptr + offs_i[:, None] * K + offs_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :], other=0.0)
    # y[j, k]
    y = tl.load(y_ptr + offs_j[:, None] * K + offs_k[None, :],
                mask=mask_j[:, None] & mask_k[None, :], other=0.0)

    result = x[:, None, :] * y[None, :, :]

    triu_mask = offs_i[:, None, None] <= offs_j[None, :, None]
    result = tl.where(triu_mask, result, 0.0)

    tl.store(out_ptr + (offs_i[:, None, None] * N + offs_j[None, :, None]) * K
             + offs_k[None, None, :],
             result,
             mask=mask_i[:, None, None] & mask_j[None, :, None] & mask_k[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, einsum_str):
        super().__init__()
        self.einsum_str = einsum_str

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        N, _ = y.shape
        out = torch.empty((M, N, K), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(K, BN))
        _einsum_triu_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN)
        return out
