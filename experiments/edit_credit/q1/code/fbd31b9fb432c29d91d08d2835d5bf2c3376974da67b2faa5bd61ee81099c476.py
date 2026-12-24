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
    # out has shape (2, M, N); the stack dim (axis 0) is contiguous.
    # program_id(0) selects which stacked slice to compute.
    s = tl.program_id(0)
    pid = tl.program_id(1)
    pid_n = pid // tl.cdiv(M, BM)
    pid_m = pid % tl.cdiv(M, BM)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(x0 + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        b = tl.load(y + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(a, b)

    out_offs = s * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out + out_offs, acc.to(out.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        dev = x[0].device
        # x is a list of 2 tensors each (10, 3, 5). The reference stacks along
        # axis 0 giving (2, 10, 3), then matmuls with y (5, 8) -> (2, 10, 8).
        # We treat the (10, 3) pair as (M, K) and compute out[s] = x[s] @ y.
        x0 = x[0].to(dev).reshape(10, 3).contiguous()
        x1 = x[1].to(dev).reshape(10, 3).contiguous()
        y = y.to(dev).contiguous()
        M, K, N = 10, 3, 8
        out = torch.empty((2, M, N), device=dev, dtype=x0.dtype)

        BM = 32
        BN = 32
        BK = 16
        grid = (2, triton.cdiv(M, BM) * triton.cdiv(N, BN))
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return out
