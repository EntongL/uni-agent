import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_ln_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, M, H, eps,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row < N
    row = tl.where(row_mask, row, 0)

    n = tl.arange(0, H)
    # x : (N, M) row-major -> x[n, m]
    m = tl.arange(0, M)
    acc = tl.zeros((BLOCK_N, H), dtype=tl.float32)
    for m0 in tl.range(0, M, 16):
        m_off = m0 + tl.arange(0, 16)
        m_mask = m_off < M
        m_off = tl.where(m_mask, m_off, 0)
        x_reg = tl.load(x_ptr + row[:, None] * M + m_off[None, :],
                        mask=row_mask[:, None] & m_mask[None, :], other=0.0)
        w_reg = tl.load(w_ptr + n[None, :] * M + m_off[:, None],
                        mask=m_mask[:, None], other=0.0)
        acc += tl.dot(x_reg, w_reg)

    bias = tl.load(b_ptr + n).to(tl.float32)
    acc = acc + bias[None, :]

    mean = tl.sum(acc, axis=1) / H
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / H
    rstd = tl.math.rsqrt(var + eps)
    y = xc * rstd[:, None]

    y = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row[:, None] * H + n[None, :], y,
             mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.hidden_dim = hidden_dim

    def forward(self, x):
        N, _ = x.shape
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        for layer in self.layers.values():
            w = layer.weight
            b = layer.bias
            H = w.shape[0]
            y = torch.empty_like(x)
            _lin_ln_kernel[grid](
                x, w, b, y,
                N, w.shape[1], H, 1e-5,
                BLOCK_N=BLOCK_N,
            )
            x = y
        return x
