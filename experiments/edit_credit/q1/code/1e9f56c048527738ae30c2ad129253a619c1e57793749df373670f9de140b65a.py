import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul_kernel(
    x_ptr, y_ptr, out_ptr,
    num_tensors,
    K: tl.constexpr, N: tl.constexpr,
    M0: tl.constexpr, M1: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # stacked tensor shape: (S, M0, M1, K)  where S = num_tensors (stack axis 0)
    # y: (K, N);  out: (S, M0, M1, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    S = num_tensors
    R = S * M0 * M1  # rows before K

    r = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    rm = r + tl.arange(0, BLOCK_M)
    rn = n0 + tl.arange(0, BLOCK_N)

    rm_mask = rm < R
    rn_mask = rn < N

    m1 = rm % M1
    tmp = rm // M1
    m0 = tmp % M0
    s = tmp // M0

    k = tl.arange(0, K)
    k_mask = k < K

    x_off = (s * (M0 * M1 * K)
             + m0 * (M1 * K)
             + m1 * K
             + k)
    x_mask = rm_mask[:, None] & k_mask[None, :]
    a = tl.load(x_ptr + x_off[:, None], mask=x_mask, other=0.0)

    y_off = k[:, None] * N + rn[None, :]
    y_mask = k_mask[:, None] & rn_mask[None, :]
    b = tl.load(y_ptr + y_off, mask=y_mask, other=0.0)

    acc = tl.dot(a, b)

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
        ref = x[0]
        dev = ref.device
        # Build stacked tensor directly on device (avoid torch.stack device mismatch).
        axis = self.stacking_axis
        shape = list(ref.shape)
        shape.insert(axis, num_tensors)
        stacked = ref.new_empty(shape)
        for i in range(num_tensors):
            stacked.select(axis, i).copy_(x[i])

        y = y.contiguous()
        out = ref.new_empty(list(stacked.shape[:-1]) + [y.shape[-1]])

        S = num_tensors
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
            M0=M0, M1=M1,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
