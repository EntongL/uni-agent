import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0, x1, y, out,
    N0, N1, K, N,
    stacking_axis, matmul_dim0, matmul_dim1,
    M0, M1, M2, M3, M4,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    n_idx = pid // num_n
    m_idx = pid % num_n

    offs_n = n_idx * BN + tl.arange(0, BN)
    offs_m = m_idx * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    mask_n = offs_n < N
    mask_m = offs_m < M0

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + offs_k
        mask_k = k_off < K
        a = tl.load(x0 + (mask_m[:, None] & mask_k[None, :]).to(x0.dtype.element_ty) * 0
                    + offs_m[:, None] * M1 + offs_k[None, :] * M2,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(y + offs_k[:, None] * M4 + offs_n[None, :] * M3,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    out_off = offs_m[:, None] * M3 + offs_n[None, :]
    tl.store(out + out_off, acc.to(out.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _stack_matmul_kernel2(
    x0, x1, y, out,
    K, N,
    M0, M1, M2, M3, M4,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    n_idx = pid // num_n
    m_idx = pid % num_n

    offs_n = n_idx * BN + tl.arange(0, BN)
    offs_m = m_idx * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    mask_n = offs_n < N
    mask_m = offs_m < M0

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + offs_k
        mask_k = k_off < K
        a = tl.load(x0 + offs_m[:, None] * M1 + offs_k[None, :] * M2,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(y + offs_k[:, None] * M4 + offs_n[None, :] * M3,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    out_off = offs_m[:, None] * M3 + offs_n[None, :]
    tl.store(out + out_off, acc.to(out.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0]
        x1 = x[1]
        x_stacked = torch.stack(x, dim=self.stacking_axis)
        out = torch.empty(x_stacked.shape[:-1] + (y.shape[-1],),
                          device=x0.device, dtype=x0.dtype)
        M = x_stacked.shape[0]
        N = y.shape[-1]
        K = x_stacked.shape[-1]

        BM = 16
        BN = 16
        BK = 16
        num_n = triton.cdiv(N, BN)
        grid = (triton.cdiv(M, BM) * num_n,)

        s = self.stacking_axis
        md0, md1 = self.matmul_dims
        # strides of stacked tensor
        s_stk = x_stacked.stride()
        s_y = y.stride()

        _stack_matmul_kernel2[grid](
            x0, x1, y, out,
            K, N,
            x_stacked.stride(0), x_stacked.stride(1), x_stacked.stride(2),
            y.stride(0), y.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
