import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_softplus(
    x_ptr, w1_ptr, b1_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Compute out = softplus(x @ w1.T + b1) where x:(M,K), w1:(N,K), b1:(N,)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        k_mask = rk < K
        # x_tile: (BLOCK_M, BLOCK_K)
        x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w_tile: w1 is (N, K), we need (BLOCK_K, BLOCK_N) i.e. w1.T tile
        w_ptrs = w1_ptr + rn[None, :] * K + rk[:, None]
        w_tile = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x_tile, w_tile)

    # Add bias
    b_ptrs = b1_ptr + rn
    bias = tl.load(b_ptrs, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # Softplus: ln(1 + exp(x))
    acc = tl.math.log(1.0 + tl.math.exp(acc))

    # Store
    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_bias(
    x_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Compute out = x @ w2.T + b2 where x:(M,K), w2:(N,K), b2:(N,)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        k_mask = rk < K
        x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_ptrs = w2_ptr + rn[None, :] * K + rk[:, None]
        w_tile = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x_tile, w_tile)

    b_ptrs = b2_ptr + rn
    bias = tl.load(b_ptrs, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_size, hidden_size)
        self.linear2 = torch.nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.output_size

        # Kernel 1: linear1 + softplus
        y1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        # Block sizes: pad to minimum 16 for tl.dot
        BM1 = max(16, triton.next_power_of_2(M))
        BN1 = max(16, triton.next_power_of_2(N1))
        BK1 = max(16, triton.next_power_of_2(K1))
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _fused_linear_softplus[grid1](
            x, self.linear1.weight, self.linear1.bias, y1,
            M, N1, K1,
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        # Kernel 2: linear2 + bias
        y2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2 = max(16, triton.next_power_of_2(M))
        BN2 = max(16, triton.next_power_of_2(N2))
        BK2 = max(16, triton.next_power_of_2(K2))
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear_bias[grid2](
            y1, self.linear2.weight, self.linear2.bias, y2,
            M, N2, K2,
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return y2
