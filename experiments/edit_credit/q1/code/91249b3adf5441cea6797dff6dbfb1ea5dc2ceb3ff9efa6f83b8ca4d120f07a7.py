import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = batch * channels * height * width
    # out shape: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    # Linear index in out: idx = ((b*height + h)*width + w)*channels + c
    for base in range(0, total, BLOCK * tl.num_programs(0)):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        w = (idx // channels) % width
        h = (idx // (channels * width)) % height
        b = idx // (channels * width * height)
        # x layout: (batch, channels, height, width)
        x_off = ((b * channels + c) * height + h) * width + w
        prev_c = (c + 1) % channels
        x_prev_off = ((b * channels + prev_c) * height + h) * width + w
        v = tl.load(x_ptr + x_off, mask=mask, other=0)
        pv = tl.load(x_ptr + x_prev_off, mask=mask, other=0)
        tl.store(out_ptr + idx, v ^ pv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, batch, channels, height, width, BLOCK=1024,
        )
        return out
