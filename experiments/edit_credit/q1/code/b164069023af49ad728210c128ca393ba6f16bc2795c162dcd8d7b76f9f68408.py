import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0, x1, y, out,
    M0, M1, M2,
    M3, M4,
    M5, M6, M7,
    N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # A is the flattened stacked tensor of shape [M0, M1, M2] with K = M2,
    # B is y of shape [K, N], C is out of shape [M0, M1, N].
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    n_idx = pid // num_n
    m_idx = pid % num_n

    offs_n = n_idx * BN + tl.arange(0, BN)
    offs_m = m_idx * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    M = M0 * M1
    K = M2

    mask_n = offs_n < N
    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + offs_k
        mask_k = k_off < K
        # A flattened row-major: index = m * K + k
        a = tl.load(x0 + offs_m[:, None] * K + k_off[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(y + k_off[:, None] * M4 + offs_n[None, :] * M3,
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    # C flattened row-major: index = m * N + n
    out_off = offs_m[:, None] * N + offs_n[None, :]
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
        # Contiguous copies so the flattened row-major layout is guaranteed.
        x0c = x0.contiguous()
        x1c = x1.contiguous()
        yc = y.contiguous()

        M0, M1, M2 = x0c.shape
        N = yc.shape[-1]
        K = M2

        out = torch.empty((M0, M1, N), device=x0c.device, dtype=x0c.dtype)

        BM = 16
        BN = 16
        BK = 16
        M = M0 * M1
        num_n = triton.cdiv(N, BN)
        grid = (triton.cdiv(M, BM) * num_n,)

        _stack_matmul_kernel[grid](
            x0c, x1c, yc, out,
            M0, M1, M2,
            yc.stride(0), yc.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            N,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
