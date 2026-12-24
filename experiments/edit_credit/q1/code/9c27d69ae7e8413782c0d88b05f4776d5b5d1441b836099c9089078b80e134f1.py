import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(x, out,
                               batch_size, C, H, W, r):
    # each program handles one (n, h, w) output block
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    # output spatial position (oh, ow) within the block
    # We loop over the r*r sub-blocks and C channels
    for oh in tl.range(r):
        for ow in tl.range(r):
            # output position
            oH = h * r + oh
            oW = w * r + ow
            for c in tl.range(C):
                # input channel index: c * r^2 + oh * r + ow
                cin = c * r * r + oh * r + ow
                val = tl.load(x + ((n * (C * r * r) + cin) * H + h) * W + w)
                val = tl.maximum(val, 0)  # relu
                # output shape: (N, C, H*r, W*r)
                out_idx = (((n * C + c) * (H * r) + oH) * (W * r) + oW)
                tl.store(out + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        N, Cin, H, W = x.shape
        r = self.r
        C = Cin // (r * r)
        out = torch.empty((N, C, H * r, W * r), device=x.device, dtype=x.dtype)
        grid = (N, H, W)
        _relu_pixel_shuffle_kernel[grid](x, out, N, C, H, W, r)
        return out
