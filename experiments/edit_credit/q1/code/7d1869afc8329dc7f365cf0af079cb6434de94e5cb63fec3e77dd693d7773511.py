import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0, x1, y, out,
    M, K, N,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = pid // tl.cdiv(M, BM)
    pid_m = pid % tl.cdiv(M, BM)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a0 = tl.load(x0 + offs_m[:, None] * K + offs_k[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        a1 = tl.load(x1 + offs_m[:, None] * K + offs_k[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(y + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a0, b)
        acc += tl.dot(a1, b)

    out_offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out + out_offs, acc.to(out.dtype.element_ty),
             mask=m_mask[:, None] & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0].contiguous()
        x1 = x[1].contiguous()
        if y.device != x0.device:
            y = y.to(x0.device)
        y = y.contiguous()
        M, K, N = x0.shape[0], x0.shape[1], y.shape[1]
        out = torch.empty((2, M, N), device=x0.device, dtype=x0.dtype)

        BM = 32
        BN = 32
        BK = 16
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        for s in range(2):
            _stack_matmul_kernel[grid](
                x0, x1, y, out[s],
                M, K, N,
                BM=BM, BK=BK, BN=BN,
            )
        return out
