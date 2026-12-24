import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_ln_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, eps,
    M: tl.constexpr, H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row < N
    row = tl.where(row_mask, row, 0)

    m = tl.arange(0, M)
    n = tl.arange(0, H)

    # x : (BLOCK_N, M), w : (H, M)  ->  out[b,h] = sum_m x[b,m] * w[h,m]
    x_reg = tl.load(x_ptr + row[:, None] * M + m[None, :],
                    mask=row_mask[:, None], other=0.0).to(tl.float32)
    w_reg = tl.load(w_ptr + n[:, None] * M + m[None, :])

    xb = tl.broadcast_to(x_reg[:, None, :], (BLOCK_N, H, M))
    wb = tl.broadcast_to(w_reg[None, :, :], (BLOCK_N, H, M))
    acc = tl.sum(xb * wb, axis=2)

    bias = tl.load(b_ptr + n).to(tl.float32)
    acc = acc + bias[None, :]

    mean = tl.sum(acc, axis=1) / H
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / H
    rstd = tl.math.rsqrt(var + eps)
    y = xc * rstd[:, None]

    y = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row[:, None] * H + n[None, :], y, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        N = x.shape[0]
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        for layer in self.layers.values():
            w = layer.weight
            b = layer.bias
            H = w.shape[0]
            M = w.shape[1]
            y = torch.empty(N, H, device=x.device, dtype=x.dtype)
            _lin_ln_kernel[grid](
                x, w, b, y,
                N, 1e-5,
                M=M, H=H, BLOCK_N=BLOCK_N,
            )
            x = y
        return x
