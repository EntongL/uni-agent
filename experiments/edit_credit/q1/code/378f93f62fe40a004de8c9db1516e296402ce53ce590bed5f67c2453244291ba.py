import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_scale_kernel(
    x_ptr,
    out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

    # softplus(x) = log(1 + exp(x)) computed in fp32 for precision.
    sp = tl.log(tl.exp(x) + 1.0)

    # x = min(softplus, 1.0)
    sp = tl.minimum(sp, 1.0)
    # x = x * 0.5
    sp = sp * 0.5
    # x = min(x, 1.0)  (no-op since sp <= 0.5 here, kept faithful to operator)
    sp = tl.minimum(sp, 1.0)
    # x = x * 2.0
    sp = sp * 2.0

    out = sp.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _softplus_min_scale_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
