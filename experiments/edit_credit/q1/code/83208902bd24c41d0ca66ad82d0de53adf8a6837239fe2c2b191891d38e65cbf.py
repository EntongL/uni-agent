import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output layout: (batch, height, width, channels)
    # element index in output: n = ((b * height + h) * width + w) * channels + c
    # x layout: (batch, channels, height, width)
    # x[b, c, h, w] at ((b * channels + c) * height + h) * width + w
    total = batch * height * width * channels
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        rest = idx // channels
        w = rest % width
        rest2 = rest // width
        h = rest2 % height
        b = rest2 // height
        src = ((b * channels + c) * height + h) * width + w
        # roll(shifts=1, dims=1) on permuted tensor (batch, height, width, channels)
        # dim 1 is height; roll by 1: new[h] = old[(h-1) % height]
        h_prev = (h - 1) % height
        src_prev = ((b * channels + c) * height + h_prev) * width + w
        v = tl.load(x_ptr + src, mask=mask, other=0)
        v_prev = tl.load(x_ptr + src_prev, mask=mask, other=0)
        tl.store(out_ptr + idx, v ^ v_prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        total = batch * height * width * channels
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](x, out, batch, channels, height, width,
                                  BLOCK=BLOCK, num_warps=4)
        return out
