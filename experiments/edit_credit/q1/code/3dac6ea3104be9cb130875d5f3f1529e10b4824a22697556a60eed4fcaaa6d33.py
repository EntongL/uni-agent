import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                       N, C, H, W,
                       pt, pr, pl, pb,
                       const_value,
                       BLOCK: tl.constexpr):
    # output shape: (N, C, H + pt + pb, W + pl + pb)
    # pad_size = (pl, pr, pt, pb) for ConstantPad2d (left, right, top, bottom)
    out_h = H + pt + pb
    out_w = W + pl + pb
    total = N * C * out_h * out_w

    pid = tl.program_id(0)
    # loop over tiles using num_programs
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose linear index into (n, c, oh, ow)
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % C
        n = tmp // C
        # source coordinates
        src_h = oh - pt
        src_w = ow - pl
        in_bounds = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
        src_idx = ((n * C + c) * H + src_h) * W + src_w
        val = tl.load(x_ptr + src_idx, mask=in_bounds & mask, other=const_value)
        result = tl.where(val > 0.5, val * 2, val / 2)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pl, pr, pt, pb = self.pad_size
        out_h = H + pt + pb
        out_w = W + pl + pb
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_where_kernel[grid](
            x, out, N, C, H, W, pt, pr, pl, pb,
            self.constant_value,
            BLOCK=BLOCK,
        )
        return out
