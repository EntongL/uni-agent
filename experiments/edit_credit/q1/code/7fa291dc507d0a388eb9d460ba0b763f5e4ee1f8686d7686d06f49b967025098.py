import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # x: [M, K], w: [N, K] (row-major), out = x @ w.T + bias
    # out: [M, N]
    # Direct element-wise dot product for exact numerical matching
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Load full x block: [BLOCK_M, K]
    x_block = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                      mask=m_mask[:, None], other=0.0)
    # Load full w block: [BLOCK_N, K]
    w_block = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                      mask=n_mask[:, None], other=0.0)

    # Compute dot product: sum over K dimension
    # x_block: [BLOCK_M, K], w_block: [BLOCK_N, K]
    # result[m, n] = sum_k x_block[m, k] * w_block[n, k]
    acc = tl.sum(x_block[:, :, None] * w_block[None, :, :], axis=1)

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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
        # x: [64, 128], w1: [256, 128], hidden: [64, 256]
        BLOCK_M1 = 64
        BLOCK_N1 = 128
        grid1 = (triton.cdiv(M, BLOCK_M1) * triton.cdiv(N1, BLOCK_N1),)
        _linear_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N1,
            K=K1,
            BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1,
            num_warps=4,
        )

        # Layer 2: out = hidden @ w2.T + bias2
        # hidden: [64, 256], w2: [512, 256], out: [64, 512]
        BLOCK_M2 = 64
        BLOCK_N2 = 128
        grid2 = (triton.cdiv(M, BLOCK_M2) * triton.cdiv(N2, BLOCK_N2),)
        _linear_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N2,
            K=N1,
            BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2,
            num_warps=4,
        )

        return out
