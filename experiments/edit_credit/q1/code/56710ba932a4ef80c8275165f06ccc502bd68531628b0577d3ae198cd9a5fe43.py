import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    X, W, B, Out,
    N,  # input feature dim (columns of X, rows of W)
    M,  # output feature dim (rows of W, cols of Out)
    BM: tl.constexpr,
    BN: tl.constexpr,
    BN_OUT: tl.constexpr,
):
    # Each program handles one row of X (a batch element).
    row = tl.program_id(0)
    x_base = X + row * N

    # Accumulate y[m] = sum_n x[n] * W[n, m] + B[m]
    # Load full x row (N <= 128) and compute dot against W tiles.
    n_off = tl.arange(0, BN)
    x = tl.load(x_base + n_off, mask=n_off < N, other=0.0)

    acc = tl.zeros((BM,), dtype=tl.float32)
    for m0 in range(0, M, BM):
        m_off = m0 + tl.arange(0, BM)
        w = tl.load(W + n_off[:, None] * M + m_off[None, :],
                    mask=(n_off[:, None] < N) & (m_off[None, :] < M),
                    other=0.0)
        acc += tl.sum(w * x[:, None], axis=0)

    b = tl.load(B + tl.arange(0, BM), mask=tl.arange(0, BM) < M, other=0.0)
    y = acc + b

    # LayerNorm over the M outputs (M is a power of two here).
    mean = tl.sum(y) / M
    centered = y - mean
    var = tl.sum(centered * centered) / M
    rstd = tl.math.rsqrt(var + 1e-5)
    normalized = centered * rstd

    out_base = Out + row * M
    m_off_out = tl.arange(0, BN_OUT)
    tl.store(out_base + m_off_out, normalized, mask=m_off_out < M)


def _linear_ln(x, w, b, out_m):
    rows, n = x.shape
    out = torch.empty((rows, out_m), device=x.device, dtype=torch.float32)
    M = out_m
    BM = max(16, triton.next_power_of_2(M))
    BN = max(16, triton.next_power_of_2(n))
    BN_OUT = triton.next_power_of_2(M)
    _linear_ln_kernel[(rows,)](
        x, w, b, out, n, M,
        BM=BM, BN=BN, BN_OUT=BN_OUT,
        num_warps=4,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            x = _linear_ln(x, layer.weight, layer.bias, layer.out_features)
        return x
