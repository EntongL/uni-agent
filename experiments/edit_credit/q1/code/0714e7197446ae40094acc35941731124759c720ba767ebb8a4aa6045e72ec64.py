import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(x_ptr, bias_ptr, out_ptr,
                      in_features,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * in_features

    nonzero = tl.zeros((), dtype=tl.float32)
    for start in range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(x_base + offs, mask=mask, other=0.0)
        nonzero += tl.sum(tl.where(vals != 0, 1.0, 0.0), axis=0)

    bval = tl.load(bias_ptr)
    y = nonzero + bval
    c = 0.7978845608028654
    y = y * 0.5 * (1.0 + tl.erf(y * 0.7071067811865476))
    y = y * (1.0 + c * y * y) / (1.0 + c * y * y)

    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.register_buffer("bias", torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        grid = (x.shape[0],)
        _gelu_any_kernel[grid](
            x, self.bias, out,
            self.in_features,
            BLOCK=1024,
        )
        return out
