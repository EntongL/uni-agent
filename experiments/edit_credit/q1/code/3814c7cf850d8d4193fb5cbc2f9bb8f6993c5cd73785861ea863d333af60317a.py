import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, batch_size, in_features,
                BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr):
    # x shape: (batch, in_features). GLU(dim=1) splits last dim in half.
    # half = in_features // 2
    # out = x[:, :half] * sigmoid(x[:, half:])
    half = in_features // 2
    b = tl.program_id(0)
    # load both halves
    offs = tl.arange(0, BLOCK_I)
    mask = offs < half
    a = tl.load(x_ptr + b * in_features + offs, mask=mask, other=0.0)
    bval = tl.load(x_ptr + b * in_features + half + offs, mask=mask, other=0.0)
    result = a * tl.sigmoid(bval)
    tl.store(out_ptr + b * half + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = x.shape[1]
        half = in_features // 2
        out = torch.empty((batch_size, half), device=x.device, dtype=x.dtype)
        BLOCK_I = 64
        _glu_kernel[(batch_size,)](x, out, batch_size, in_features,
                                   BLOCK_B=1, BLOCK_I=BLOCK_I)
        return out
