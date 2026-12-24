import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width, BLOCK: tl.constexpr):
    total = batch * channels * height * width
    stride_hw = channels * width * height
    for base in range(0, total, BLOCK * tl.num_programs(0)):
        idx = (base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        mask = idx < total
        c = (idx % channels).to(tl.int32)
        w = ((idx // channels) % width).to(tl.int32)
        h = ((idx // (channels * width)) % height).to(tl.int32)
        b = (idx // stride_hw).to(tl.int32)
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
