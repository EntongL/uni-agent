import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x0_ptr, x1_ptr, y_ptr, out_ptr,
    K: tl.constexpr, N: tl.constexpr,
    M0: tl.constexpr, M1: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # x0, x1: (M0, M1, K) each; y: (K, N); out: (2, M0, M1, N)
    # row index r in [0, 2*M0*M1): s = r // (M0*M1), rem = r % (M0*M1)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    R2 = M0 * M1
    R = 2 * R2

    r = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    rm = r + tl.arange(0, BLOCK_M)
    rn = n0 + tl.arange(0, BLOCK_N)

    rm_mask = rm < R
    rn_mask = rn < N

    s = rm // R2
    rem = rm % R2
    m0 = rem // M1
    m1 = rem % M1

    k = tl.arange(0, K)
    k_mask = k < K

    elem_off = m0 * (M1 * K) + m1 * K + k
    x_mask = rm_mask[:, None] & k_mask[None, :]
    a0 = tl.load(x0_ptr + elem_off[:, None], mask=x_mask, other=0.0)
    a1 = tl.load(x1_ptr + elem_off[:, None], mask=x_mask, other=0.0)
    a = tl.where((s == 0)[:, None], a0, a1)

    y_off = k[:, None] * N + rn[None, :]
    y_mask = k_mask[:, None] & rn_mask[None, :]
    b = tl.load(y_ptr + y_off, mask=y_mask, other=0.0)

    acc = tl.dot(a, b)

    out_off = s * (R2 * N) + m0 * (M1 * N) + m1 * N + rn
    out_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(out_ptr + out_off, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0].contiguous()
        x1 = x[1].contiguous()
        y = y.contiguous()

        M0 = x0.shape[0]
        M1 = x0.shape[1]
        K = x0.shape[2]
        N = y.shape[-1]

        out = torch.empty((2, M0, M1, N),
                          device=x0.device, dtype=x0.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        R = 2 * M0 * M1
        grid = (triton.cdiv(R, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _stack_matmul_kernel[grid](
            x0, x1, y, out,
            K=K, N=N,
            M0=M0, M1=M1,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
