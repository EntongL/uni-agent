import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, N, K, OUT_STRIDE, OUT_COL_OFF,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # OUT[m, OUT_COL_OFF + n] = 2 * (X @ W^T + B)[m, n]
    # W is (N, K) row-major (torch.nn.Linear weight layout).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        x_ptrs = X + offs_m[:, None] * K + k_offs[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_ptrs = W + offs_n[:, None] * K + k_offs[None, :]
        w = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    b = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += b[None, :]

    out_ptrs = OUT + offs_m[:, None] * OUT_STRIDE + (OUT_COL_OFF + offs_n)[None, :]
    tl.store(out_ptrs, (acc * 2.0).to(OUT.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim
        self.input_dim = input_dim
        self.output_dim1 = output_dim1
        self.output_dim2 = output_dim2

    def forward(self, x):
        M = x.shape[0]
        K = self.input_dim
        N1 = self.output_dim1
        N2 = self.output_dim2

        out = torch.empty((M, N1 + N2), device=x.device, dtype=x.dtype)

        w1 = self.linear1.weight
        b1 = self.linear1.bias
        w2 = self.linear2.weight
        b2 = self.linear2.bias

        BM = 16
        BN = 16
        BK = 32

        # Part 1: columns [0, N1)
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_kernel[grid1](x, w1, b1, out, M, N1, K, N1 + N2, 0,
                              BM=BM, BN=BN, BK=BK)

        # Part 2: columns [N1, N1+N2)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _linear_kernel[grid2](x, w2, b2, out, M, N2, K, N1 + N2, N1,
                              BM=BM, BN=BN, BK=BK)

        return out
