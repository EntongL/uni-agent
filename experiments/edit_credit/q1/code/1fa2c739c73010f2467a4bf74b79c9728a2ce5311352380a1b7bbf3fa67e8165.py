import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xt = tl.math.tanh(x)
    # fmod(xt, 1.0): truncate toward zero. trunc(xt) = copysign(floor(|xt|), xt)
    xt_trunc = tl.copysign(tl.floor(tl.abs(xt)), xt)
    y = xt - xt_trunc
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_fmod_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
