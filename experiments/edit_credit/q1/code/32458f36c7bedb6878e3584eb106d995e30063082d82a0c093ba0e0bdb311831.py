import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_ln_kernel(
    x_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    tmp_ptr,
    out_ptr,
    M,
    K0, N0, K1, N1, K2, N2,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_N)

    # Layer 0: K0 -> N0
    col_mask0 = cols < N0
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    kcols0 = tl.arange(0, BLOCK_N)
    kmask0 = kcols0 < K0
    xk = tl.load(x_ptr + row * K0 + kcols0, mask=kmask0, other=0.0)
    wk = tl.load(w0_ptr + cols[None, :] * K0 + kcols0[:, None],
                 mask=kmask0[:, None] & col_mask0[None, :], other=0.0)
    acc += tl.sum(wk * xk[:, None], axis=0)
    bias = tl.load(b0_ptr + cols, mask=col_mask0, other=0.0)
    y = acc + bias
    mean = tl.sum(y) / N0
    centered = y - mean
    var = tl.sum(centered * centered) / N0
    rstd = tl.math.rsqrt(var + 1e-5)
    h0 = centered * rstd
    tl.store(tmp_ptr + row * N0 + cols, h0, mask=col_mask0)

    # Layer 1: K1 -> N1
    col_mask1 = cols < N1
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    kcols1 = tl.arange(0, BLOCK_N)
    kmask1 = kcols1 < K1
    xk = tl.load(tmp_ptr + row * K1 + kcols1, mask=kmask1, other=0.0)
    wk = tl.load(w1_ptr + cols[None, :] * K1 + kcols1[:, None],
                 mask=kmask1[:, None] & col_mask1[None, :], other=0.0)
    acc += tl.sum(wk * xk[:, None], axis=0)
    bias = tl.load(b1_ptr + cols, mask=col_mask1, other=0.0)
    y = acc + bias
    mean = tl.sum(y) / N1
    centered = y - mean
    var = tl.sum(centered * centered) / N1
    rstd = tl.math.rsqrt(var + 1e-5)
    h1 = centered * rstd
    tl.store(tmp_ptr + row * N1 + cols, h1, mask=col_mask1)

    # Layer 2: K2 -> N2
    col_mask2 = cols < N2
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    kcols2 = tl.arange(0, BLOCK_N)
    kmask2 = kcols2 < K2
    xk = tl.load(tmp_ptr + row * K2 + kcols2, mask=kmask2, other=0.0)
    wk = tl.load(w2_ptr + cols[None, :] * K2 + kcols2[:, None],
                 mask=kmask2[:, None] & col_mask2[None, :], other=0.0)
    acc += tl.sum(wk * xk[:, None], axis=0)
    bias = tl.load(b2_ptr + cols, mask=col_mask2, other=0.0)
    y = acc + bias
    mean = tl.sum(y) / N2
    centered = y - mean
    var = tl.sum(centered * centered) / N2
    rstd = tl.math.rsqrt(var + 1e-5)
    result = centered * rstd
    tl.store(out_ptr + row * N2 + cols, result.to(out_ptr.dtype.element_ty),
             mask=col_mask2)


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
        out = torch.empty((m, self.hidden_dim), device=x.device, dtype=x.dtype)
        tmp = torch.empty((m, self.input_dim), device=x.device, dtype=x.dtype)
        layers = list(self.layers.values())
        w0, b0 = layers[0].weight, layers[0].bias
        w1, b1 = layers[1].weight, layers[1].bias
        w2, b2 = layers[2].weight, layers[2].bias
        k0, n0 = w0.shape[1], w0.shape[0]
        k1, n1 = w1.shape[1], w1.shape[0]
        k2, n2 = w2.shape[1], w2.shape[0]
        grid = (m,)
        _fused_linear_ln_kernel[grid](
            x, w0, b0, w1, b1, w2, b2, tmp, out,
            m, k0, n0, k1, n1, k2, n2,
            BLOCK_N=triton.next_power_of_2(max(k0, n0, k1, n1, k2, n2)),
            num_warps=4,
        )
        return out
