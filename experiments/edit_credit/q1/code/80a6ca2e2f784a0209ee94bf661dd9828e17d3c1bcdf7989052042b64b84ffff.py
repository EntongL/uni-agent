import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    total, planes,
    BLOCK: tl.constexpr,
):
    # out[b, c, h, w] = expm1(x[b, c, h, w]) + bias[c]
    # channel c derived from element index and planes = H * W (NCHW layout)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        c = (idx // planes).to(tl.int32)
        b_val = tl.load(bias_ptr + c, mask=mask, other=0.0)
        val = tl.exp(x_val + 1.0) - 1.0 + b_val
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        planes = x.shape[2] * x.shape[3]
        BLOCK = 1024
        grid = (256,)
        _expm1_bias_kernel[grid](
            x, self.bias, out,
            total, planes,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
