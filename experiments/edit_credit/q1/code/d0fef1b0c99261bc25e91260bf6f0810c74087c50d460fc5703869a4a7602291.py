import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    LN_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, N)

    acc = tl.zeros((BM, N), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))

    # LayerNorm over the full N (N == LN_BLOCK, single tile)
    mean = tl.sum(acc, axis=1) / N
    centered = acc - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / N
    rstd = tl.rsqrt(var + 1e-5)
    y = centered * rstd[:, None]

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y, mask=(offs_m[:, None] < M))


def _kaiming_init(n):
    return torch.empty(n).uniform_(-1.0 / math.sqrt(n), 1.0 / math.sqrt(n))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.register_parameter("layer0_w", nn.Parameter(_kaiming_init(input_dim * hidden_dim)))
        for i in range(1, num_layers):
            self.register_parameter(f"layer{i}_w", nn.Parameter(_kaiming_init(hidden_dim * hidden_dim)))

    def forward(self, x):
        M = x.shape[0]
        x = x.contiguous()
        BM = 16
        BK = 32
        for i in range(self.num_layers):
            K = self.input_dim if i == 0 else self.hidden_dim
            N = self.hidden_dim
            w = getattr(self, f"layer{i}_w")
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _linear_ln_kernel[(M // BM,)](
                x, w, y,
                M, N, K,
                BM=BM, BK=BK, LN_BLOCK=N,
            )
            x = y
        return x
