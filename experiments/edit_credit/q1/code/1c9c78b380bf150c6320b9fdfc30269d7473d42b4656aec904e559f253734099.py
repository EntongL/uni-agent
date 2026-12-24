import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0, x1, y, out,
    R, C, K, N,
    S1, S2,
    BS: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    # out shape: (2, R, C, N). x0/x1 shape: (R, C, K). y shape: (K, N).
    # result[i, r, c, n] = sum_k (x0[r,c,k] + x1[r,c,k]) * y[k, n]
    pid = tl.program_id(0)
    pid_n = pid // ((R * C) // BS)
    pid_rc = pid % ((R * C) // BS)

    offs_rc = pid_rc * BS + tl.arange(0, BS)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # x is (R, C, K) contiguous: offset = (rc // C) * C * K + (rc % C) * K + k
    # out is (2, R, C, N) contiguous: offset = 2 * rc * N + n
    a0 = tl.load(x0 + offs_rc[:, None] * K + tl.arange(0, BK)[None, :],
                 mask=(tl.arange(0, BK)[None, :] < K), other=0.0)
    a1 = tl.load(x1 + offs_rc[:, None] * K + tl.arange(0, BK)[None, :],
                 mask=(tl.arange(0, BK)[None, :] < K), other=0.0)
    b = tl.load(y + tl.arange(0, BK)[:, None] * N + offs_n[None, :],
                mask=(tl.arange(0, BK)[:, None] < K), other=0.0)

    acc = tl.dot(a0, b) + tl.dot(a1, b)

    out_offs = offs_rc[:, None] * N + offs_n[None, :]
    tl.store(out + out_offs, acc)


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

        R, C, K = x0.shape
        N = y.shape[1]
        out = torch.empty((2, R, C, N), device=x0.device, dtype=x0.dtype)

        BS = 32
        BN = 32
        BK = K
        grid = ((R * C // BS) * (N // BN),)
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            R, C, K, N,
            x0.stride(0), x0.stride(1),
            BS=BS, BK=BK, BN=BN,
        )
        return out
