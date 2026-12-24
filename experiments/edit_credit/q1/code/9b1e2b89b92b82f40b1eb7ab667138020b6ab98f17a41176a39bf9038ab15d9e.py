import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    IN_FEATURES: tl.constexpr,
    OUT_FEATURES: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, OUT_FEATURES)
    offs_in = tl.arange(0, IN_FEATURES)
    x = tl.load(x_ptr + row * IN_FEATURES + offs_in)
    w = tl.load(w_ptr + cols[None, :] * IN_FEATURES + offs_in[:, None])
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
            IN_FEATURES=self.in_features,
            OUT_FEATURES=self.out_features,
        )
        return out
