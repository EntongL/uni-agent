import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gemm_kernel(
    A_ptr, B_ptr, Bias_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # C = relu(A @ B.T + bias), matching nn.Linear on row-major weights.
    #   A: [M, K] activations
    #   B: [N, K] nn.Linear.weight (row n is the linear output-n weight)
    #   Bias: [N]
    #   C: [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        rk_mask = rk < K
        a = tl.load(A_ptr + rm[:, None] * K + rk[None, :],
                    mask=rm_mask[:, None] & rk_mask[None, :], other=0.0)
        b = tl.load(B_ptr + rn[:, None] * K + rk[None, :],
                    mask=rn_mask[:, None] & rk_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(Bias_ptr + rn, mask=rn_mask, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    acc = acc.to(C_ptr.dtype.element_ty)
    tl.store(C_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=rm_mask[:, None] & rn_mask[None, :])


@triton.jit
def _any_logical_and_kernel(
    X2_ptr, Out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # out[r, n] = torch.any(x2[r, :], dim=1) & (x2[r, n] > 0)
    #
    # tl.max on a bool tile is an OR-reduce (== any over the cols). Because
    # x2 is post-ReLU, "any(x2>0 over cols)" reduces to the exact float sign
    # test used by the reference's logical_and(x_any, x>0): a float is >0
    # exactly when it is nonzero, so x2[r,n] is exactly positive iff
    # tl.max(x2[r, :]) > 0. Both the any flag and the per-element predicate
    # are thus evaluated from the same exact-float x2 value with no rounding.
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    rm_mask = rm < M
    rn = tl.arange(0, BN)

    for n0 in range(0, N, BN):
        cols = n0 + rn
        col_mask = cols < N
        m2 = rm_mask[:, None] & col_mask[None, :]
        xv = tl.load(X2_ptr + rm[:, None] * N + cols[None, :], mask=m2, other=0.0)
        anyv = tl.max(xv, 1) > 0.0
        pos = xv > 0.0
        outv = anyv[:, None] & pos
        tl.store(Out_ptr + rm[:, None] * N + cols[None, :], outv, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        in_dtype = x.dtype
        M, K = x.shape
        N = self.hidden_size

        w1 = self.fc1.weight.to(in_dtype)   # [N, K]
        b1 = self.fc1.bias.to(in_dtype)     # [N]
        w2 = self.fc2.weight.to(in_dtype)   # [N, N]
        b2 = self.fc2.bias.to(in_dtype)     # [N]

        BM, BN, BK = 16, 16, 16

        x1 = torch.empty((M, N), dtype=in_dtype, device=dev)
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_gemm_kernel[grid1](x, w1, b1, x1, M, N, K, BM=BM, BN=BN, BK=BK)

        x2 = torch.empty((M, N), dtype=in_dtype, device=dev)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_gemm_kernel[grid2](x1, w2, b2, x2, M, N, N, BM=BM, BN=BN, BK=BK)

        out = torch.empty((M, N), dtype=torch.bool, device=dev)
        grid3 = (triton.cdiv(M, BM),)
        _any_logical_and_kernel[grid3](x2, out, M, N, BM=BM, BN=BN)
        return out
