import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr, in_features,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    result = tl.cumsum(x, axis=0)
    tl.store(out_ptr + row * in_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        in_features = x.shape[1]
        _relu_cumsum_kernel[(x.shape[0],)](
            x, out, in_features,
            BLOCK=triton.next_power_of_2(in_features),
        )
        return out
