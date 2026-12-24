import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clip_kernel(X, Out, clip_val, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x = tl.load(X + offsets, mask=mask)
    # nn.Softplus default: beta=1, threshold=20
    # softplus(x) = log(1 + exp(x)) for x < threshold else x
    sp = tl.where(x < 20.0, tl.log(1.0 + tl.exp(x)), x)
    # clip max=clip_val (min defaults to -inf)
    res = tl.minimum(sp, clip_val)
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clipping_value):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clipping_value = clipping_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _softplus_clip_kernel[grid](x, out, self.clipping_value, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
