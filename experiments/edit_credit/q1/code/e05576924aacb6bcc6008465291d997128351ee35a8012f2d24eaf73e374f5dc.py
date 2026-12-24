import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(x == float('-inf'), 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _adaptive_avgpool2d_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w, out_h, out_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel) and loops over output spatial dims
    pid = tl.program_id(0)
    bc = pid  # batch * channels index

    b = bc // channels
    ch = bc % channels

    for oh in range(0, out_h):
        for ow in range(0, out_w):
            in_h0 = (oh * in_h) // out_h
            in_h1 = ((oh + 1) * in_h) // out_h
            in_w0 = (ow * in_w) // out_w
            in_w1 = ((ow + 1) * in_w) // out_w

            # Load the region as a 2D block
            h_offs = tl.arange(0, BLOCK_H)
            w_offs = tl.arange(0, BLOCK_W)
            h_mask = h_offs < (in_h1 - in_h0)
            w_mask = w_offs < (in_w1 - in_w0)
            mask2d = h_mask[:, None] & w_mask[None, :]

            # Compute base index for this (b, ch, in_h0, in_w0)
            base = ((b * channels + ch) * in_h + in_h0) * in_w + in_w0
            # 2D offsets: row stride is in_w
            offsets = h_offs[:, None] * in_w + w_offs[None, :]
            region = tl.load(x_ptr + base + offsets, mask=mask2d, other=0.0)
            total = tl.sum(region)
            count = tl.sum(mask2d.to(tl.float32))
            avg = total / count

            out_idx = ((b * channels + ch) * out_h + oh) * out_w + ow
            tl.store(out_ptr + out_idx, avg)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        # Step 1: isneginf -> float
        isneginf_out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK1 = 1024
        grid1 = (triton.cdiv(n_elements, BLOCK1),)
        _isneginf_kernel[grid1](x, isneginf_out, n_elements, BLOCK=BLOCK1)

        # Step 2: adaptive avg pool 2d
        batch, channels, in_h, in_w = x.shape
        out_h, out_w = self.output_size
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.float32, device=x.device)
        grid2 = (batch * channels,)
        _adaptive_avgpool2d_kernel[grid2](
            isneginf_out, out,
            batch, channels, in_h, in_w, out_h, out_w,
            BLOCK_H=64, BLOCK_W=64,
        )
        return out
