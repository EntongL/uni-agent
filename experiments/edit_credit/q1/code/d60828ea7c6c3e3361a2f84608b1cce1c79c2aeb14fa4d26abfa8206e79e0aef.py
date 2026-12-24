import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x: [M, K], w: [N, K] (row-major), out = x @ w.T + bias
    # out: [M, N]
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _matmul_bias_fused_kernel(
    x_ptr, w1_ptr, bias1_ptr, w2_ptr, bias2_ptr, out_ptr,
    M, N1, K1, N2,
    BLOCK_M: tl.constexpr, BLOCK_N1: tl.constexpr, BLOCK_K1: tl.constexpr,
    BLOCK_N2: tl.constexpr, BLOCK_K2: tl.constexpr,
):
    # Layer 1: hidden = x @ w1.T + bias1, x: [M, K1], w1: [N1, K1], hidden: [M, N1]
    # Layer 2: out = hidden @ w2.T + bias2, w2: [N2, N1], out: [M, N2]
    pid = tl.program_id(0)
    num_n2_blocks = tl.cdiv(N2, BLOCK_N2)
    pid_m = pid // num_n2_blocks
    pid_n2 = pid % num_n2_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # Layer 1: compute full hidden [BLOCK_M, N1]
    hidden = tl.zeros((BLOCK_M, BLOCK_N1), dtype=x_ptr.dtype.element_ty)
    offs_k1 = tl.arange(0, BLOCK_K1)
    for k1 in range(0, tl.cdiv(K1, BLOCK_K1)):
        a_ptrs = x_ptr + (offs_m[:, None] * K1) + (k1 * BLOCK_K1 + offs_k1[None, :])
        b1_ptrs = w1_ptr + (tl.arange(0, BLOCK_N1)[None, :] * K1) + (k1 * BLOCK_K1 + offs_k1[:, None])
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b1 = tl.load(b1_ptrs, mask=(k1 * BLOCK_K1 + offs_k1 < K1)[:, None], other=0.0)
        hidden += tl.dot(a, b1)

    bias1 = tl.load(bias1_ptr + tl.arange(0, BLOCK_N1))
    hidden += bias1[None, :]

    # Layer 2: out = hidden @ w2.T + bias2
    offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    n2_mask = offs_n2 < N2
    offs_k2 = tl.arange(0, BLOCK_K2)

    acc = tl.zeros((BLOCK_M, BLOCK_N2), dtype=x_ptr.dtype.element_ty)
    for k2 in range(0, tl.cdiv(N1, BLOCK_K2)):
        h_ptrs = hidden  # already in registers
        w2_ptrs = w2_ptr + (offs_n2[None, :] * N1) + (k2 * BLOCK_K2 + offs_k2[:, None])
        w2_tile = tl.load(w2_ptrs, mask=(k2 * BLOCK_K2 + offs_k2 < N1)[:, None], other=0.0)
        acc += tl.dot(h_ptrs, w2_tile)

    bias2 = tl.load(bias2_ptr + offs_n2, mask=n2_mask, other=0.0)
    acc += bias2[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N2) + offs_n2[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n2_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = torch.nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = torch.nn.Parameter(torch.randn(hidden_features))
        self.weight2 = torch.nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = torch.nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M, K1 = x.shape
        N1 = self.weight1.shape[0]
        N2 = self.weight2.shape[0]

        hidden = torch.empty(M, N1, dtype=x.dtype, device=x.device)
        out = torch.empty(M, N2, dtype=x.dtype, device=x.device)

        # Layer 1: hidden = x @ w1.T + bias1
        BLOCK_M1 = 64
        BLOCK_N1 = 256
        BLOCK_K1 = 128
        grid1 = (triton.cdiv(M, BLOCK_M1) * triton.cdiv(N1, BLOCK_N1),)
        _matmul_bias_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N1, K1,
            BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
        )

        # Layer 2: out = hidden @ w2.T + bias2
        BLOCK_M2 = 64
        BLOCK_N2 = 128
        BLOCK_K2 = 128
        grid2 = (triton.cdiv(M, BLOCK_M2) * triton.cdiv(N2, BLOCK_N2),)
        _matmul_bias_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N2, N1,
            BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2, BLOCK_K=BLOCK_K2,
        )

        return out
