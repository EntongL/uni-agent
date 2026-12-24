import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clip_kernel(x_ptr, out_ptr, n_elements, clip_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Softplus with beta=1, threshold=20:
    #   x > 20 -> x
    #   x < -20 -> exp(x)
    #   else -> log(1 + exp(x))
    sp = tl.where(x > 20.0, x, tl.where(x < -20.0, tl.exp(x), tl.log(1.0 + tl.exp(x))))
    sp = tl.minimum(sp, clip_val)
    tl.store(out_ptr + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clipping_value):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clipping_value = clipping_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_clip_kernel[grid](x, out, n_elements, self.clipping_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
