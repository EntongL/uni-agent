import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_flat(x_ptr, idx_ptr, p_ptr, out_ptr,
                     x_stride_b, idx_stride_b,
                     B, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < B * C
    b = offs // C
    c = offs % C
    idx = tl.load(idx_ptr + b * idx_stride_b, mask=mask, other=0)
    gathered = tl.load(x_ptr + b * x_stride_b + idx, mask=mask, other=0.0)
    p = tl.load(p_ptr + c, mask=mask, other=0.0)
    out = gathered * p
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, C = x.shape
        out = torch.empty_like(x)
        param_to_use = self.param_dict["param_0"]
        BLOCK = 256
        total = B * C
        grid = (triton.cdiv(total, BLOCK),)
        _gather_mul_flat[grid](x, indices, param_to_use, out,
                               x.stride(0), indices.stride(0),
                               B, C, BLOCK=BLOCK)
        return out
