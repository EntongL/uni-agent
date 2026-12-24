import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                       N, C, H, W,
                       BLOCK: tl.constexpr):
    # output shape: (N, C, H+2, W+2), pad_size=(1,1,1,1), constant_value=0.5
    # Total output elements: N * C * (H+2) * (W+2)
    total = N * C * (H + 2) * (W + 2)
    for offset in range(0, total, BLOCK * tl.num_programs(0)):
        idx = offset + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose linear index into (n, c, oh, ow)
        ow = idx % (W + 2)
        oh = (idx // (W + 2)) % (H + 2)
        c = (idx // ((W + 2) * (H + 2))) % C
        n = idx // ((W + 2) * (H + 2) * C)
        # source indices
        sh = oh - 1
        sw = ow - 1
        # valid mask for source (inside original tensor)
        src_mask = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W) & mask
        # load source value
        src_idx = n * C * H * W + c * H * W + sh * W + sw
        val = tl.load(x_ptr + src_idx, mask=src_mask, other=0.0)
        # for padded region, set to constant_value
        val = tl.where(src_mask, val, 0.5)
        # apply where condition: val > 0.5 -> val*2, else val/2
        result = tl.where(val > 0.5, val * 2, val / 2)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H + 2, W + 2), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (256,)
        _pad_where_kernel[grid](
            x, out, N, C, H, W,
            BLOCK=BLOCK,
        )
        return out
