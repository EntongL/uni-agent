import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_row_kernel(
    X, W, B, OUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BK: tl.constexpr,
):
    # One program per output row m. Computes out[m, :] = x[m, :] @ W^T + bias.
    m = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)

    x_row = tl.load(X + m * K + offs_k)
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((N,), dtype=tl.float32)
    for _ in range(0, K, BK):
        w_tile = tl.load(w_ptrs)
        acc += tl.sum(w_tile * x_row[None, :], axis=1)
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc += bias

    tl.store(OUT + m * N + offs_n, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, weight_shape, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BK = triton.next_power_of_2(K)
        _addmm_row_kernel[(M,)](x, w, b, out, M, N, K, BK=BK)
        return out
