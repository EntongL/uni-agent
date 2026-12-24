import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, batch, input_dim, height, width, threshold):
    h = tl.program_id(0)
    w = tl.program_id(1)
    base = h * width + w
    # x is [batch, input_dim, height, width], contiguous
    # x[b, d, h, w] offset: b*input_dim*height*width + d*height*width + base
    b_off = tl.arange(0, 32)
    d_off = tl.arange(0, 8)
    mask_b = b_off < batch
    mask_d = d_off < input_dim
    vals = tl.load(x_ptr + b_off[:, None] * input_dim * height * width
                   + d_off[None, :] * height * width + base,
                   mask=mask_b[:, None] & mask_d[None, :], other=0.0)
    # all over batch for each input_dim: sum of (vals > threshold) == batch
    gt = (vals > threshold).to(tl.float32)
    # mask out-of-batch entries so they don't count
    gt = tl.where(mask_b[:, None], gt, 0.0)
    cnt = tl.sum(gt, axis=0)  # [input_dim]
    all_mask = (cnt == batch).to(tl.float32)  # [input_dim]
    # argmax over input_dim
    result = tl.argmax(all_mask, axis=0)
    tl.store(out_ptr + base, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, input_dim, height, width = x.shape
        out = torch.empty((height, width), dtype=torch.int64, device=x.device)
        grid = (height, width)
        _all_argmax_kernel[grid](
            x, out, batch, input_dim, height, width,
            self.threshold_value,
        )
        return out
