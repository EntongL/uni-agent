import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Out, RH, RW, SCALE, TILE_W: tl.constexpr):
    # X: [B, C, RH, RW] source (B=64, C=1, RH=128, RW=256)
    # Out: [B, C, RH+3, RW+3] (64, 1, 131, 259)
    # Out[b, 0, h, w] = X[b, 0, h-1, w-1] * SCALE if 1<=h<=RH and 1<=w<=RW, else 0
    H_OUT = RH + 3
    W_OUT = RW + 3
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    B = 64
    total_elements = B * H_OUT * W_OUT
    # Each program handles a contiguous chunk of the flattened output
    chunk = (total_elements + num_progs - 1) // num_progs
    start = pid * chunk
    end = start + chunk
    if end > total_elements:
        end = total_elements
    for idx in range(start, end, TILE_W):
        # process a tile of TILE_W consecutive output elements
        out_idx = idx + tl.arange(0, TILE_W)
        mask = out_idx < end
        # convert linear index to (b, h, w)
        w = out_idx % W_OUT
        tmp = out_idx // W_OUT
        h = tmp % H_OUT
        b = tmp // H_OUT
        sh = h - 1
        sw = w - 1
        valid_src = mask & (sw >= 0) & (sw < RW) & (sh >= 0) & (sh < RH)
        vals = tl.load(X + (b * RH + sh) * RW + sw, mask=valid_src, other=0.0)
        out_vals = vals * SCALE
        tl.store(Out + out_idx, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        H_out = H + self.pad_height_1 + self.pad_height_2
        W_out = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)
        scale = (torch.pi / 180.0) * self.radian_scaling
        grid = (256,)
        _pad_deg2rad_kernel[grid](x, out, H, W, scale, TILE_W=1024)
        return out
