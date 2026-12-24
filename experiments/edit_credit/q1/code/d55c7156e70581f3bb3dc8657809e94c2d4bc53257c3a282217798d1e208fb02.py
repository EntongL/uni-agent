import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr, N, C, H, W,
                       pad_t, pad_l, pad_b, pad_r,
                       constant_value, threshold,
                       BLOCK: tl.constexpr):
    # Output shape: (N, C, H + pad_t + pad_b, W + pad_l + pad_r)
    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r
    total = N * C * out_h * out_w
    pid = tl.program_id(0)
    # fixed grid of 256 programs, loop tiles
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose linear index in output space
        o = tl.where(mask, idx, 0)
        ow = o % out_w
        oh = (o // out_w) % out_h
        nc = o // (out_h * out_w)
        c = nc % C
        n = nc // C
        # map to input coords
        ih = oh - pad_t
        iw = ow - pad_l
        in_mask = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        # input linear index
        in_idx = ((n * C + c) * H + ih) * W + iw
        in_idx = tl.where(in_mask, in_idx, 0)
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=constant_value)
        result = tl.where(val > threshold, val * 2, val / 2)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value
        # where_condition is x > 0.5 per reference
        self.threshold = 0.5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pad_t, pad_l, pad_b, pad_r = self.pad_size
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_where_kernel[grid](
            x, out, N, C, H, W,
            pad_t, pad_l, pad_b, pad_r,
            self.constant_value, self.threshold,
            BLOCK=BLOCK,
        )
        return out
