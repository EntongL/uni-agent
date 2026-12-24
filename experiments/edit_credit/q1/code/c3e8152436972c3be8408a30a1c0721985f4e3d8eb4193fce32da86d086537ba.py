import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_zeros_kernel(x_ptr, out_ptr,
                         B, C, H, W,
                         BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops over (b, h, w) output columns.
    # For each column, reduce over the reduction dim C.
    # a = abs(x) along C; b = zeros_like(x) -> 0, so cosine_similarity == 0.
    total = B * H * W
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for col in range(pid, total, nprog):
        b = col // (H * W)
        rem = col % (H * W)
        h = rem // W
        w = rem % W

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < C

        a = tl.load(x_ptr + b * C * H * W + h * W + w + offs * H * W,
                    mask=mask, other=0.0)
        a = tl.abs(a)
        bvec = tl.zeros([BLOCK_SIZE], dtype=a.dtype)

        dot_ab = tl.sum(a * bvec)
        norm_a = tl.sqrt(tl.sum(a * a))
        norm_b = tl.sqrt(tl.sum(bvec * bvec))
        denom = norm_a * norm_b

        val = tl.where(denom == 0, 0.0, dot_ab / denom)

        tl.store(out_ptr + b * C * H * W + h * W + w + offs * H * W,
                 val, mask=mask)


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
        grid = (256,)
        _cosine_zeros_kernel[grid](x, out, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
