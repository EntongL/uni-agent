import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    total_out,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out
    base = offs * 2
    x0 = tl.load(x_ptr + base, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + base + 1, mask=mask, other=0.0)
    s = tl.sigmoid(x0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = x1 * s
    r = tl.fmod(y, 2.0)
    res = r + b
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3]),
            dtype=x.dtype,
            device=x.device,
        )
        total_out = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total_out, BLOCK),)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, total_out, BLOCK=BLOCK)
        return out
