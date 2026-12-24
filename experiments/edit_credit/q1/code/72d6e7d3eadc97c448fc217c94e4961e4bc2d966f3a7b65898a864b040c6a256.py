import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad2d_kernel(X, OUT,
                        B, C, H, W, OH, OW,
                        pad_left, pad_right, pad_top, pad_bottom,
                        N_ITEMS,
                        BLOCK_SIZE: tl.constexpr):
    num_programs = tl.num_programs(0)
    for pid in tl.range(0, N_ITEMS, num_programs):
        b = pid // (C * OH * OW)
        r = pid % (C * OH * OW)
        c = r // (OH * OW)
        rem = r % (OH * OW)
        oh = rem // OW
        ow = rem % OW

        src_h = oh - pad_top
        src_w = ow - pad_left

        in_bounds = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < BLOCK_SIZE

        x_base = X + ((b * C + c) * H + src_h) * W + src_w
        x = tl.load(x_base + offs, mask=mask & in_bounds, other=0.0)
        val = tl.math.rsqrt(x + 1e-5)
        val = tl.where(in_bounds, val, 0.0)

        out_base = OUT + ((b * C + c) * OH + oh) * OW + ow
        tl.store(out_base + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding):
        super().__init__()
        self.padding = padding

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.padding
        B, C, H, W = x.shape
        OH = H + pad_top + pad_bottom
        OW = W + pad_left + pad_right
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        Wp = W + pad_left + pad_right
        BLOCK_SIZE = max(16, triton.next_power_of_2(Wp))
        n_items = B * C * OH * OW
        NUM_PROGS = min(256, n_items)
        _rsqrt_pad2d_kernel[(NUM_PROGS,)](
            x, out, B, C, H, W, OH, OW,
            pad_left, pad_right, pad_top, pad_bottom,
            n_items,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
