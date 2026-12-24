import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x_ptr, y_ptr, out_ptr,
    num_tensors,
    K: tl.constexpr, N: tl.constexpr,
    STACK_AXIS: tl.constexpr,
    M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Output shape: stacked tensor (M0, STACK_AXIS, M1, M2) @ (K, N) -> (M0, STACK_AXIS, M1, M2, N)
    # For reference: x is list of (10,3,5), stack axis 0 -> (2,10,3,5); y (5,8); out (2,10,3,5,8)
    # Flatten stacked dims into rows R = M0*STACK_AXIS*M1*M2.
    # Here STACK_AXIS=0, so stacked tensor shape (num_tensors, 10, 3, 5).
    # We treat stacked tensor as 4D: (S, D0, D1, D2) with S=num_tensors.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # total rows = S * M1 * M2 (with D0=M1=10, D1=M2=3, D2=K=5 in this case)
    # Generic: stacked dims = [S, M0, M1, M2]; K is last dim (M2).
    # rows = S * M0 * M1
    S = num_tensors
    R = S * M0 * M1  # rows before K

    r = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    rm = r + tl.arange(0, BLOCK_M)
    rn = n0 + tl.arange(0, BLOCK_N)

    rm_mask = rm < R
    rn_mask = rn < N

    # Decompose row index r into (s, m0, m1)
    m1 = rm % M1
    tmp = rm // M1
    m0 = tmp % M0
    s = tmp // M0

    # Source tensor s base: each tensor is (M0, M1, K) contiguous
    # element (m0, m1, k) at offset s*(M0*M1*K) + m0*(M1*K) + m1*K + k
    k = tl.arange(0, K)
    k_mask = k < K

    x_off = (s * (M0 * M1 * K)
             + m0 * (M1 * K)
             + m1 * K
             + k)
    x_mask = rm_mask[:, None] & k_mask[None, :]
    a = tl.load(x_ptr + x_off[:, None], mask=x_mask, other=0.0)

    # y: (K, N), element (k, n) at k*N + n
    y_off = k[:, None] * N + rn[None, :]
    y_mask = k_mask[:, None] & rn_mask[None, :]
    b = tl.load(y_ptr + y_off, mask=y_mask, other=0.0)

    acc = tl.dot(a, b)

    # output offset: (s, m0, m1, n) -> s*(M0*M1*N) + m0*(M1*N) + m1*N + n
    out_off = (s * (M0 * M1 * N)
               + m0 * (M1 * N)
               + m1 * N
               + rn)
    out_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(out_ptr + out_off, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        num_tensors = len(x)
        # concat all tensors along stacking_axis
        stacked = torch.stack(x, dim=self.stacking_axis)
        # stacked shape: for axis 0 -> (S, D0, D1, D2)
        # y shape (K, N)
        y = y.contiguous()
        out = torch.empty(stacked.shape[:-1] + (y.shape[-1],),
                          device=stacked.device, dtype=stacked.dtype)

        S = num_tensors
        # stacked is (S, M0, M1, K)
        M0 = stacked.shape[1]
        M1 = stacked.shape[2]
        K = stacked.shape[3]
        N = y.shape[-1]

        BLOCK_M = 32
        BLOCK_N = 32
        R = S * M0 * M1
        grid = (triton.cdiv(R, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _stack_matmul_kernel[grid](
            stacked, y, out,
            num_tensors,
            K=K, N=N,
            STACK_AXIS=self.stacking_axis,
            M0=M0, M1=M1, M2=K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
