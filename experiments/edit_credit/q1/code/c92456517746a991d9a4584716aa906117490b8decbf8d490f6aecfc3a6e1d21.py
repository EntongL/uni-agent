import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0, x1, y, out,
    S0, S1, S2,
    M, K, N,
    BS: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = pid // (M // BS)
    pid_m = pid % (M // BS)

    offs_m = pid_m * BS + tl.arange(0, BS)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BS, BN), dtype=out.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        kmask = offs_k < K
        a0 = tl.load(x0 + offs_m[:, None] * S1 + offs_k[None, :] * S2,
                     mask=kmask[None, :], other=0.0)
        a1 = tl.load(x1 + offs_m[:, None] * S1 + offs_k[None, :] * S2,
                     mask=kmask[None, :], other=0.0)
        b = tl.load(y + offs_k[:, None] * N + offs_n[None, :],
                    mask=kmask[:, None], other=0.0)
        acc += tl.dot(a0, b)
        acc += tl.dot(a1, b)

    out_offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out + out_offs, acc, mask=(offs_m[:, None] < M))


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

        BS = 32
        BN = 32
        BK = 16
        grid = (2 * (M // BS) * (N // BN),)
        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            x0.stride(0), x0.stride(1), x0.stride(2),
            M, K, N,
            BS=BS, BK=BK, BN=BN,
        )
        return out
