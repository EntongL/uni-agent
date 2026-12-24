import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, outer, C, BLOCK: tl.constexpr):
    # x shape: (outer, 2*C), output shape: (outer, C)
    # GLU splits along last dim: a = x[..., :C], b = x[..., C:]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < outer * C
    o = offs // C
    c = offs % C
    a = tl.load(x_ptr + o * (2 * C) + c, mask=mask, other=0.0)
    b = tl.load(x_ptr + o * (2 * C) + C + c, mask=mask, other=0.0)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        C = x.shape[-1] // 2
        outer = x.numel() // x.shape[-1]
        out = torch.empty(outer * C, device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = ((outer * C + BLOCK - 1) // BLOCK,)
        _relu6_glu_kernel[grid](x, out, outer, C, BLOCK=BLOCK)
        out_shape = list(x.shape)
        out_shape[-1] = C
        return out.reshape(out_shape)
