import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_kernel(
    x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, IN_DIM, HIDDEN,
    BLOCK_M: tl.constexpr, BLOCK_IN: tl.constexpr, BLOCK_H: tl.constexpr,
):
    # Each program handles a tile of rows [row0, row0+BLOCK_M)
    row0 = tl.program_id(0) * BLOCK_M
    rows = row0 + tl.arange(0, BLOCK_M)
    row_mask = rows < M

    # Load input tile [BLOCK_M, IN_DIM]
    cols_in = tl.arange(0, BLOCK_IN)
    x = tl.load(x_ptr + rows[:, None] * IN_DIM + cols_in[None, :],
                mask=row_mask[:, None], other=0.0)

    # Layer 0: y = x @ W0^T + b0  (W0 is [HIDDEN, IN_DIM])
    cols_h = tl.arange(0, BLOCK_H)
    w0 = tl.load(w0_ptr + cols_h[:, None] * IN_DIM + cols_in[None, :])
    b0 = tl.load(b0_ptr + cols_h)
    y0 = tl.dot(x, tl.trans(w0)) + b0[None, :]

    # LayerNorm over the hidden dim (single row vector of length HIDDEN)
    mean = tl.sum(y0, axis=1) / HIDDEN
    centered = y0 - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / HIDDEN
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    ln0 = centered * inv_std[:, None]

    # Layer 1: y1 = ln0 @ W1^T + b1  (W1 is [HIDDEN, HIDDEN])
    w1 = tl.load(w1_ptr + cols_h[:, None] * HIDDEN + cols_h[None, :])
    b1 = tl.load(b1_ptr + cols_h)
    y1 = tl.dot(ln0, tl.trans(w1)) + b1[None, :]

    # LayerNorm
    mean1 = tl.sum(y1, axis=1) / HIDDEN
    centered1 = y1 - mean1[:, None]
    var1 = tl.sum(centered1 * centered1, axis=1) / HIDDEN
    inv_std1 = 1.0 / tl.sqrt(var1 + 1e-5)
    ln1 = centered1 * inv_std1[:, None]

    # Layer 2: out = ln1 @ W2^T + b2  (W2 is [HIDDEN, HIDDEN])
    w2 = tl.load(w2_ptr + cols_h[:, None] * HIDDEN + cols_h[None, :])
    b2 = tl.load(b2_ptr + cols_h)
    out = tl.dot(ln1, tl.trans(w2)) + b2[None, :]

    tl.store(out_ptr + rows[:, None] * HIDDEN + cols_h[None, :], out,
             mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        layers = list(self.layers.values())
        w0, b0 = layers[0].weight, layers[0].bias
        w1, b1 = layers[1].weight, layers[1].bias
        w2, b2 = layers[2].weight, layers[2].bias

        M = x.shape[0]
        in_dim = w0.shape[1]
        hidden = w0.shape[0]

        out = torch.empty((M, hidden), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_mlp_kernel[grid](
            x, w0, b0, w1, b1, w2, b2, out,
            M, in_dim, hidden,
            BLOCK_M=BLOCK_M, BLOCK_IN=in_dim, BLOCK_H=hidden,
            num_warps=4,
        )
        return out
