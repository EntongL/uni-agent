import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, x_cols, y_cols, rows,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n_grid = tl.cdiv(y_cols, BN)
    row = pid // n_grid
    col = (pid % n_grid) * BN

    if row >= rows:
        return

    offs_m = row * BM + tl.arange(0, BM)
    offs_n = col + tl.arange(0, BN)
    m_mask = offs_m < rows
    n_mask = offs_n < y_cols

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, x_cols, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < x_cols
        x = tl.load(x_ptr + (offs_m[:, None] * x_cols) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_k[:, None] * y_cols) + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)

    b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += b[None, :]
    tl.store(out_ptr + (offs_m[:, None] * y_cols) + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _layernorm_kernel(x_ptr, out_ptr, cols, eps,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / cols
    centered = x - mean
    var = tl.sum(centered * centered) / cols
    inv = tl.math.rsqrt(var + eps)
    y = centered * inv
    tl.store(out_ptr + row * cols + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        cols = self.input_dim
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            y_cols = self.hidden_dim
            y = torch.empty((x.shape[0], y_cols), device=dev, dtype=x.dtype)
            BM = 16
            BN = max(16, y_cols)
            BK = max(16, cols)
            grid = (tl.cdiv(x.shape[0], BM) * tl.cdiv(y_cols, BN),)
            _linear_kernel[grid](x, layer.weight, layer.bias, y,
                                 cols, y_cols, x.shape[0],
                                 BM=BM, BN=BN, BK=BK)
            out = torch.empty((x.shape[0], y_cols), device=dev, dtype=x.dtype)
            _layernorm_kernel[(x.shape[0],)](y, out, y_cols, 1e-5, BLOCK=y_cols)
            x = out
        return x
