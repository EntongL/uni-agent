import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_all_kernel(x_ptr, out_ptr, channels, height, width, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * channels * height * width
    # all over dims (1,2,3): every element must be inf
    all_inf = tl.full([1], 1, dtype=tl.int32)
    for c in range(channels):
        for h in range(height):
            for w in range(0, width, BLOCK):
                offs = w + tl.arange(0, BLOCK)
                mask = offs < width
                vals = tl.load(base + (c * height + h) * width + offs, mask=mask, other=0.0)
                is_inf = tl.abs(vals) == float('inf')
                # if any non-inf in this tile, all_inf becomes 0
                tile_all = tl.min(tl.where(mask, is_inf, 1), 0)
                all_inf = all_inf * tile_all
    tl.store(out_ptr + batch, all_inf.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty(batch, dtype=torch.bool, device=x.device)
        grid = (batch,)
        _isinf_all_kernel[grid](x, out, channels, height, width, BLOCK=64)
        return out
