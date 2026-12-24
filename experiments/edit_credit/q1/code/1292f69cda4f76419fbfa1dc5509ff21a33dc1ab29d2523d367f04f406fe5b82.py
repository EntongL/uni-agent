import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_bias_kernel(
    S, W, LB, B, OUT,
    K, N,
):
    i = tl.program_id(0)
    j = tl.program_id(1)
    m = i // N
    n = i % N
    # per-output dot of row m of S with column n of W (S = sigmoid(x), already computed),
    # then add linear bias (row n) and the module bias (row n). scalar loads, no tiles.
    acc = tl.zeros((1,), dtype=S.dtype.element_ty)
    for k in range(0, K):
        acc += tl.load(S + m * K + k) * tl.load(W + n * K + k)
    acc = acc + tl.load(LB + n) + tl.load(B + n)
    tl.store(OUT + i, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        W = self.linear.weight
        LB = self.linear.bias
        B = self.bias
        N = W.shape[0]
        # sigmoid stage: numerically identical to nn.Sigmoid forward (exact, not a fusion)
        s = torch.sigmoid(x)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = (M * N, 1)
        _mm_bias_kernel[grid](s, W, LB, B, out, K, N)
        return out
