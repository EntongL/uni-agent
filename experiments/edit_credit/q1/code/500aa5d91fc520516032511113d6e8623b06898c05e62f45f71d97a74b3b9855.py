import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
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
        wk = tl.load(w_ptr + (k0 + tl.arange(0, BLOCK_K)) * N + cols,
                     mask=kmask[:, None] & col_mask[None, :], other=0.0)
        acc += tl.sum(xk[:, None] * wk, axis=0)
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

    def forward(self, x):
        out = x
        for layer in self.layers.values():
            n = layer.weight.shape[0]
            k = layer.weight.shape[1]
            m = out.shape[0]
            res = torch.empty((m, n), device=out.device, dtype=out.dtype)
            grid = (m,)
            _linear_ln_kernel[grid](
                out, layer.weight, layer.bias, res,
                m, n, k,
                BLOCK_M=1, BLOCK_N=triton.next_power_of_2(n),
                BLOCK_K=triton.next_power_of_2(k),
                num_warps=4,
            )
            out = res
        return out
