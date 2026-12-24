import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_flip_pad_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0) + tl.minimum(x, 0.0) * 0.01
    # flip along feature axis: output col j (0..in_features-1) = y[in_features-1-j]
    # ConstantPad1d (0,1): output width = in_features + 1, pad at the end (col in_features = 0)
    out_cols = tl.arange(0, BLOCK + 1)
    out_mask = out_cols < (in_features + 1)
    # for out col c in [0, in_features): value = y[in_features-1-c]
    src = in_features - 1 - out_cols
    src_mask = (out_cols < in_features) & (src >= 0)
    val = tl.load(x_ptr + row * in_features + src, mask=src_mask, other=0.0)
    val = tl.maximum(val, 0.0) + tl.minimum(val, 0.0) * 0.01
    tl.store(out_ptr + row * (in_features + 1) + out_cols, val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        rows = x.numel() // self.in_features
        out = torch.empty((rows, 1, self.in_features + 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.in_features)
        _leakyrelu_flip_pad_kernel[(rows,)](
            x, out, self.in_features, BLOCK=BLOCK,
        )
        return out
