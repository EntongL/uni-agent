import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, OUT,
                  M, N1, N2, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program computes one (BM, BN) tile of the fused output
    #   OUT[m, c] = 2 * (X @ W^T + B)[m, c - col_off]
    # The tile's columns [col_start, col_start+BN) lie entirely in the linear1
    # region (col_start < N1) or the linear2 region (col_start >= N1); BN
    # divides N1 so a tile never straddles the cat boundary.  The weight/bias
    # source is selected branch-free with tl.where (both index sets are kept
    # in-bounds so no masking is needed).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    col_start = pid_n * BN
    is_r1 = col_start < N1  # scalar region flag

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    r = tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    x = tl.load(x_ptrs)  # (BM, BK)

    # In-bounds local column indices for each weight; the inactive side is 0.
    n1_idx = tl.where(is_r1, col_start + r, 0)            # valid when region1
    n2_idx = tl.where(is_r1, 0, (col_start - N1) + r)     # valid when region2

    w1_ptrs = W1 + n1_idx[:, None] * K + offs_k[None, :]
    w2_ptrs = W2 + n2_idx[:, None] * K + offs_k[None, :]
    w1 = tl.load(w1_ptrs)  # (BN, BK)
    w2 = tl.load(w2_ptrs)  # (BN, BK)
    w = tl.where(is_r1, w1, w2)

    b1 = tl.load(B1 + n1_idx)
    b2 = tl.load(B2 + n2_idx)
    b = tl.where(is_r1, b1, b2)

    acc = tl.dot(x, tl.trans(w))  # (BM, BN)
    acc += b[None, :]

    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + (col_start + r)[None, :]
    tl.store(out_ptrs, (acc * 2.0).to(OUT.dtype.element_ty))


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
        BN = 8
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N1 + N2, BN))
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, N1, N2, K,
                            BM=BM, BN=BN, BK=BK)

        return out
