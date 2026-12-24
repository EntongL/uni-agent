import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_zeros_kernel(x_ptr, out_ptr,
                         C, H, W,
                         BLOCK_SIZE: tl.constexpr):
    # Each program handles one (b, h, w) column across the reduction dim C.
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // W
    w = hw % W

    base = x_ptr + b * C * H * W + h * W + w
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    # a = abs(x) along the reduction dim; b = zeros_like(x) -> 0
    a = tl.load(base + offs * H * W, mask=mask, other=0.0)
    a = tl.abs(a)
    b = tl.zeros([BLOCK_SIZE], dtype=a.dtype)

    dot_ab = tl.sum(a * b)
    norm_a = tl.sqrt(tl.sum(a * a))
    norm_b = tl.sqrt(tl.sum(b * b))
    denom = norm_a * norm_b

    # cosine_similarity: dot / (norm_a * norm_b); 0/0 -> 0
    val = tl.where(denom == 0, 0.0, dot_ab / denom)

    out_base = out_ptr + b * C * H * W + h * W + w
    tl.store(out_base + offs * H * W, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(C)
        grid = (B, H * W)
        _cosine_zeros_kernel[grid](x, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
