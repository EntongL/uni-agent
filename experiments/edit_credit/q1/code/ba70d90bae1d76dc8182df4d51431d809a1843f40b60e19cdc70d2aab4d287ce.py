import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_2d_kernel(x_ptr, out_ptr, H, W, pad_w, pad_h,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # operates on a single (n, c) plane of size (H, W)
    plane = tl.program_id(0)
    out_h = H + 2 * pad_h
    out_w = W + 2 * pad_w
    h_idx = tl.arange(0, BLOCK_H)
    w_idx = tl.arange(0, BLOCK_W)
    src_h = h_idx - pad_h
    src_w = w_idx - pad_w
    h_mask = h_idx < out_h
    w_mask = w_idx < out_w
    src_h_mask = (src_h >= 0) & (src_h < H)
    src_w_mask = (src_w >= 0) & (src_w < W)
    load_mask = h_mask[:, None] & src_h_mask[:, None] & w_mask[None, :] & src_w_mask[None, :]
    vals = tl.load(x_ptr + plane * H * W + src_h[:, None] * W + src_w[None, :],
                   mask=load_mask, other=0.0)
    store_mask = h_mask[:, None] & w_mask[None, :]
    tl.store(out_ptr + plane * out_h * out_w + h_idx[:, None] * out_w + w_idx[None, :],
             vals, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out_h = H + 2 * self.pad_height
        out_w = W + 2 * self.pad_width
        out = torch.zeros((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(out_h)
        BLOCK_W = triton.next_power_of_2(out_w)
        grid = (N * C,)
        _zero_pad_2d_kernel[grid](
            x, out, H, W, self.pad_width, self.pad_height,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
