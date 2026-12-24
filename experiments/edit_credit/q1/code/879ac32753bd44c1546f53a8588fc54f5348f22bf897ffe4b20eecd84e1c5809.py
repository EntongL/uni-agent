import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                            IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr):
    row = tl.program_id(0)
    x_row = tl.load(x_ptr + row * IN_FEATURES + tl.arange(0, IN_FEATURES))
    out_idx = tl.arange(0, OUT_FEATURES)
    w = tl.load(weight_ptr + out_idx[:, None] * IN_FEATURES + tl.arange(0, IN_FEATURES)[None, :])
    result = tl.sum(w * x_row[None, :], axis=1)
    mask = out_idx >= row
    result = tl.where(mask, result, 0.0)
    bias = tl.load(bias_ptr + out_idx)
    out = result * bias
    tl.store(out_ptr + row * OUT_FEATURES + out_idx, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            IN_FEATURES=self.in_features, OUT_FEATURES=self.out_features,
        )
        return out
