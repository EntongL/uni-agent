import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    d1, d2,
    BLK: tl.constexpr,
):
    # grid: (C, H, W)
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # output coords
    oh = pid_h
    ow = pid_w

    # source coords after flipping dims d1, d2
    if d1 == 1:
        sh = H - 1 - oh
    else:
        sh = oh
    if d2 == 2:
        sw = W - 1 - ow
    else:
        sw = ow

    src_idx = ((pid_c * H + sh) * W + sw)
    x_val = tl.load(x_ptr + src_idx)

    # triu: keep if (last dim) col >= row, else 0
    keep = (ow >= oh).to(x_val.dtype)
    out_val = x_val * keep

    out_idx = ((pid_c * H + oh) * W + ow)
    tl.store(out_ptr + out_idx, out_val)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (C, H, W)
        _flip_triu_kernel[grid](
            x, out,
            C, H, W,
            dim1, dim2,
            BLK=1,
            num_warps=1,
        )
        return out
