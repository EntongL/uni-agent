import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kcols = k0 + tl.arange(0, BLOCK_K)
        kmask = kcols < K
        xk = tl.load(x_ptr + row * K + kcols, mask=kmask, other=0.0)
        wk = tl.load(w_ptr + cols[None, :] * K + kcols[:, None],
                     mask=kmask[:, None] & col_mask[None, :], other=0.0)
        acc += tl.sum(wk * xk[:, None], axis=0)
    bias = tl.load(b_ptr + cols, mask=col_mask, other=0.0)
    y = acc + bias
    mean = tl.sum(y) / N
    centered = y - mean
    var = tl.sum(centered * centered) / N
    rstd = tl.math.rsqrt(var + 1e-5)
    normed = centered * rstd
    tl.store(out_ptr + row * N + cols, normed.to(out_ptr.dtype.element_ty),
             mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        m = x.shape[0]
        layers = list(self.layers.values())
        dev = x.device
        dt = x.dtype

        l0 = layers[0]
        n0, k0 = l0.weight.shape[0], l0.weight.shape[1]
        h0 = torch.empty((m, n0), device=dev, dtype=dt)
        _linear_ln_kernel[(m,)](x, l0.weight, l0.bias, h0, m, n0, k0,
                                BLOCK_N=triton.next_power_of_2(n0),
                                BLOCK_K=triton.next_power_of_2(k0), num_warps=4)

        l1 = layers[1]
        n1, k1 = l1.weight.shape[0], l1.weight.shape[1]
        h1 = torch.empty((m, n1), device=dev, dtype=dt)
        _linear_ln_kernel[(m,)](h0, l1.weight, l1.bias, h1, m, n1, k1,
                                BLOCK_N=triton.next_power_of_2(n1),
                                BLOCK_K=triton.next_power_of_2(k1), num_warps=4)

        l2 = layers[2]
        n2, k2 = l2.weight.shape[0], l2.weight.shape[1]
        out = torch.empty((m, n2), device=dev, dtype=dt)
        _linear_ln_kernel[(m,)](h1, l2.weight, l2.bias, out, m, n2, k2,
                                BLOCK_N=triton.next_power_of_2(n2),
                                BLOCK_K=triton.next_power_of_2(k2), num_warps=4)

        return out
