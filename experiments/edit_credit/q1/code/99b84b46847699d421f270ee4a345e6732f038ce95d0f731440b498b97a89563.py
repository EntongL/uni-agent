import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_clamp_gt_kernel(x_ptr, out_ptr,
                              B, C, H_in, W_in, H_out, W_out,
                              scale_h, scale_w,
                              BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)  # each program handles one (b, c, h_out) row block of width
    # We'll flatten: program_id(0) over total_out_rows = B*C*H_out, program_id(1) over width blocks
    h_w_block = tl.program_id(1)

    # decode row
    b = row_idx // (C * H_out)
    rem = row_idx % (C * H_out)
    c = rem // H_out
    h_out = rem % H_out

    # source row
    h_in = h_out // scale_h

    base_src = (b * C + c) * H_in * W_in + h_in * W_in
    offs_w_block = h_w_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_w = offs_w_block < W_out
    w_in = offs_w_block // scale_w
    src_offs = base_src + w_in
    vals = tl.load(x_ptr + src_offs, mask=mask_w)
    vals = tl.clamp(vals, -1.0, 1.0)
    vals = tl.where(vals > 0.5, vals, 0.0)

    # output offset
    base_dst = (b * C + c) * H_out * W_out + h_out * W_out
    tl.store(out_ptr + base_dst + offs_w_block, vals, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, in_channels):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        sf = self.scale_factor
        scale_h = int(round(sf))
        scale_w = int(round(sf))
        H_out = H_in * scale_h
        W_out = W_in * scale_w
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        # number of width blocks per row
        num_w_blocks = triton.cdiv(W_out, BLOCK_SIZE)
        total_rows = B * C * H_out
        grid = (total_rows, num_w_blocks)
        _upsample_clamp_gt_kernel[grid](x, out,
                                        B, C, H_in, W_in, H_out, W_out,
                                        scale_h, scale_w,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return out
