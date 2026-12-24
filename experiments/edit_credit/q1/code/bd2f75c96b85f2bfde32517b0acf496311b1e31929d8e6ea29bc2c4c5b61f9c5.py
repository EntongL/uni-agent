import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_B: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, out_features)
    offs_in = tl.arange(0, in_features)
    x = tl.load(x_ptr + row * in_features + offs_in)
    w = tl.load(w_ptr + cols[None, :] * in_features + offs_in[:, None])
    y = tl.sum(x[None, :] * w, axis=1) + tl.load(b_ptr + cols)
    y = y * tl.sigmoid(y)
    out = tl.max(y, axis=0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.silu = nn.SiLU()

    def forward(self, x):
        out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _linear_silu_max_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            x.shape[0], self.in_features, self.out_features,
            BLOCK_B=16,
        )
        return out
