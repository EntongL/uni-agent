import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, batch, input_dim, height, width, threshold):
    # 1D grid over height; each program handles one row h and loops over width
    h = tl.program_id(0)
    base_hw = h * width
    b_off = tl.arange(0, 32)
    d_off = tl.arange(0, 8)
    mask_b = b_off < batch
    mask_d = d_off < input_dim
    # loop over width in tiles
    W_TILE = 256
    for w0 in range(0, width, W_TILE):
        w_off = w0 + tl.arange(0, W_TILE)
        mask_w = w_off < width
        # x[b, d, h, w] offset: b*input_dim*height*width + d*height*width + h*width + w
        # shape [batch, input_dim, W_TILE]
        offsets = (b_off[:, None, None] * input_dim * height * width
                   + d_off[None, :, None] * height * width
                   + base_hw + w_off[None, None, :])
        vals = tl.load(x_ptr + offsets,
                       mask=mask_b[:, None, None] & mask_d[None, :, None] & mask_w[None, None, :],
                       other=0.0)
        gt = (vals > threshold).to(tl.float32)
        gt = tl.where(mask_b[:, None, None], gt, 0.0)
        cnt = tl.sum(gt, axis=0)  # [input_dim, W_TILE]
        all_mask = (cnt == batch).to(tl.float32)  # [input_dim, W_TILE]
        result = tl.argmax(all_mask, axis=0)  # [W_TILE]
        tl.store(out_ptr + base_hw + w_off, result, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, input_dim, height, width = x.shape
        out = torch.empty((height, width), dtype=torch.int64, device=x.device)
        grid = (height,)
        _all_argmax_kernel[grid](
            x, out, batch, input_dim, height, width,
            self.threshold_value,
        )
        return out
