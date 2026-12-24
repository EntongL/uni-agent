import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr, in_features, out_features,
                        batch_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    x_row = x_ptr + row * in_features
    # ReLU over the input row, then cumsum along dim=1.
    # The reference applies relu to x (shape [batch, in_features]) and
    # cumsums along dim=1, producing [batch, in_features].
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    vals = tl.load(x_row + cols, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    result = tl.cumsum(vals, axis=0)
    out_row = out_ptr + row * in_features
    tl.store(out_row + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        in_features = x.shape[1]
        BLOCK = 128
        grid = (batch_size,)
        _relu_cumsum_kernel[grid](
            x, out, in_features, self.out_features, batch_size,
            BLOCK=BLOCK,
        )
        return out
