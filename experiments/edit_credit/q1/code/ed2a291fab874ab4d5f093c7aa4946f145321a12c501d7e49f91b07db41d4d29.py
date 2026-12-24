import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = batch * channels * height * width
    # output layout: (batch, height, width, channels)
    # x layout: (batch, channels, height, width)
    # permute -> (batch, height, width, channels); roll along dim1 (height)
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        o = base + tl.arange(0, BLOCK)
        mask = o < total
        hw = height * width
        b = o // hw
        rem = o % hw
        h = rem // width
        w = rem % width
        c = o % channels
        x_idx = b * (channels * hw) + c * hw + h * width + w
        h_prev = (h - 1) % height
        x_prev_idx = b * (channels * hw) + c * hw + h_prev * width + w
        cur = tl.load(x_ptr + x_idx, mask=mask, other=0)
        prev = tl.load(x_ptr + x_prev_idx, mask=mask, other=0)
        tl.store(out_ptr + o, cur ^ prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, batch, channels, height, width, BLOCK=BLOCK,
        )
        return out.float()
