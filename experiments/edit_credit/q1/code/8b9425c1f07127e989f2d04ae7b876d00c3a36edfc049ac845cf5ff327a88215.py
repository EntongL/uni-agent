import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(X, W, B, OUT,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # OUT[m, n] = 2 * (X @ W^T + B)[m, n]
    # W is (N, K) row-major (torch.nn.Linear weight layout).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    x = tl.load(x_ptrs)  # (BM, BK)

    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptrs)  # (BN, BK)

    acc = tl.dot(x, tl.trans(w))  # (BM, BN)

    b = tl.load(B + offs_n)
    acc += b[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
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
        N = N1 + N2

        # cat(linear1(x), linear2(x), dim=1) == x @ [W1;W2]^T + [B1;B2]
        # so the whole fused op is a single GEMM against the stacked weights.
        W = torch.cat((self.linear1.weight, self.linear2.weight), dim=0)  # (N, K)
        B = torch.cat((self.linear1.bias, self.linear2.bias), dim=0)      # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_kernel[grid](x, W, B, out, M, N, K,
                                   BM=BM, BN=BN, BK=BK)

        return out
