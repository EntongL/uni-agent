import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(A, B, C, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # one program computes the whole (M, N) product C = A @ B (K looped in BK
    # slices so every tl.dot tile is >=16) and folds each row to its scalar
    # minimum over the N columns, which is stored to C.
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    tl.store(C + offs_m, tl.min(acc, axis=1))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = self.out_features

        # full-power-of-two block sizes (>=16) so the tl.dot tile is valid
        BM = 1 << (M - 1).bit_length()
        BN = 1 << (N - 1).bit_length()
        BK = 32

        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        _matmul_min_kernel[(1,)](x, weight, out, M, N, K, BM=BM, BN=BN, BK=BK)

        return out
