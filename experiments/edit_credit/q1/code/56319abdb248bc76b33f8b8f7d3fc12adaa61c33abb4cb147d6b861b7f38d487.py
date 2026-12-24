import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(X, Other, Out, N: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, N))
    o = tl.load(Other + tl.arange(0, M))
    # isin: x[i] is in other if any j: x[i] == o[j]
    mask = tl.max((x[:, None] == o[None, :]).to(tl.int32), axis=1)
    tl.store(Out + row * N + tl.arange(0, N), mask.to(tl.float32))


@triton.jit
def _matmul_kernel(A, W, Out, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    a = tl.load(A + row * K + tl.arange(0, K))
    w = tl.load(W + tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :])
    out = tl.sum(a[:, None] * w, axis=0)
    tl.store(Out + row * N + tl.arange(0, N), out)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.input_size = input_size
        self.other_size = other_size if isinstance(other_size, int) else other_size[0]
        self.matmul_size = matmul_size if isinstance(matmul_size, int) else matmul_size[0]

    def forward(self, x):
        isin_out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _isin_kernel[(x.shape[0],)](x, self.other, isin_out, N=x.shape[1], M=self.other_size)
        out = torch.empty((x.shape[0], self.matmul_size), dtype=torch.float32, device=x.device)
        _matmul_kernel[(x.shape[0],)](isin_out, self.matmul_weight, out, M=self.matmul_size, K=x.shape[1], N=self.matmul_size)
        return out
