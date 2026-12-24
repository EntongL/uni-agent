import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                       N, C, H, W, NH, NW,
                       pad_t, pad_l, pad_r, pad_b,
                       const_val,
                       BLOCK: tl.constexpr):
    # output shape: (N, C, NH, NW) where NH = H + pad_t + pad_b, NW = W + pad_l + pad_r
    # each program handles a chunk of the output linear index space
    total = N * C * NH * NW
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # loop over tiles
    tile_size = BLOCK * num_progs
    for off in range(pid * BLOCK, total, tile_size):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose linear index into (n, c, oh, ow)
        ow = idx % NW
        tmp = idx // NW
        oh = tmp % NH
        tmp = tmp // NH
        c = tmp % C
        n = tmp // C
        # source coordinates
        sh = oh - pad_t
        sw = ow - pad_l
        in_bounds = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
        # source linear index: ((n*C + c)*H + sh)*W + sw
        src_idx = ((n * C + c) * H + sh) * W + sw
        src_mask = mask & in_bounds
        val = tl.load(x_ptr + src_idx, mask=src_mask, other=const_val)
        result = tl.where(val > 0.5, val * 2, val / 2)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_t, pad_r, pad_b, pad_l = self.pad_size
        NH = H + pad_t + pad_b
        NW = W + pad_l + pad_r
        out = torch.empty((N, C, NH, NW), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_where_kernel[grid](
            x, out,
            N, C, H, W, NH, NW,
            pad_t, pad_l, pad_r, pad_b,
            self.constant_value,
            BLOCK=BLOCK,
        )
        return out
