import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_multiply_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    pad_l, pad_r, pad_t, pad_b,
    multiplier,
    total,
    BLOCK: tl.constexpr,
):
    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r

    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        ow = offs % out_w
        tmp = offs // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % C
        n = tmp // C

        src_h = oh - pad_t
        src_w = ow - pad_l

        valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

        src_idx = ((n * C + c) * H + src_h) * W + src_w
        val = tl.load(x_ptr + src_idx, mask=valid & mask, other=0.0)
        val = val * multiplier
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value, multiplier):
        super().__init__()
        self.padding_value = padding_value
        self.multiplier = multiplier

    def forward(self, x):
        pad_l, pad_r, pad_t, pad_b = self.padding_value
        N, C, H, W = x.shape
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        total = N * C * out_h * out_w
        BLOCK = 1024
        grid = (256,)

        _pad_multiply_kernel[grid](
            x, out,
            N, C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            self.multiplier,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
