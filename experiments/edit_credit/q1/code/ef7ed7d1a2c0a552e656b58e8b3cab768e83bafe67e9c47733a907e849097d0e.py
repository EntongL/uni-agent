import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(X, Other, W, Out, N: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, N))
    o = tl.load(Other + tl.arange(0, M))
    # isin: x[i] is in other if any j: x[i] == o[j]
    mask = tl.max((x[:, None] == o[None, :]).to(tl.int32), axis=1).to(tl.float32)
    # matmul: mask (N,) @ W (N, K) -> (K,)
    w = tl.load(W + tl.arange(0, N)[:, None] * K + tl.arange(0, K)[None, :])
    out = tl.sum(mask[:, None] * w, axis=0)
    tl.store(Out + row * K + tl.arange(0, K), out)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.other_size = other_size if isinstance(other_size, int) else other_size[0]
        self.matmul_K = matmul_size[1] if not isinstance(matmul_size, int) else 1

    def forward(self, x):
        out = torch.empty((x.shape[0], self.matmul_K), dtype=torch.float32, device=x.device)
        _isin_matmul_kernel[(x.shape[0],)](x, self.other, self.matmul_weight, out, N=x.shape[1], M=self.other_size, K=self.matmul_K)
        return out
