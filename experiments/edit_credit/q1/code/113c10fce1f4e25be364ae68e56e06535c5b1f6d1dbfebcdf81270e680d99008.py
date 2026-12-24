import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                        IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr):
    row = tl.program_id(0)
    # x is [batch, IN_FEATURES], w is [IN_FEATURES, OUT_FEATURES]
    # compute x[row] @ w -> [OUT_FEATURES], then min
    x = tl.load(x_ptr + row * IN_FEATURES + tl.arange(0, IN_FEATURES))
    w = tl.load(w_ptr + tl.arange(0, IN_FEATURES)[:, None] * OUT_FEATURES
                + tl.arange(0, OUT_FEATURES)[None, :])
    result = tl.sum(x[:, None] * w, axis=0)
    min_val = tl.min(result, axis=0)
    tl.store(out_ptr + row, min_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        _matmul_min_kernel[(x.shape[0],)](
            x, self.weight, out,
            IN_FEATURES=self.in_features, OUT_FEATURES=self.out_features,
        )
        return out
