import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    BLOCK: tl.constexpr,
):
    # out shape: (batch, height, width, channels), dtype int64
    # out[b, h, w, c] = int64(x[b, c, h, w]) ^ int64(x[b, (c-1)%channels, h, w])
    total = batch * height * width * channels
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        bw = idx // channels
        w = bw % width
        bh = bw // width
        h = bh % height
        b = bh // height

        # x layout: (batch, channels, height, width)
        # offset = ((b*channels + c)*height + h)*width + w
        x_off = ((b * channels + c) * height + h) * width + w
        prev_c = tl.where(c == 0, channels - 1, c - 1)
        x_prev_off = ((b * channels + prev_c) * height + h) * width + w

        val = tl.load(x_ptr + x_off, mask=mask, other=0).to(tl.int64)
        prev = tl.load(x_ptr + x_prev_off, mask=mask, other=0).to(tl.int64)
        tl.store(out_ptr + idx, val ^ prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=torch.int64, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, batch, channels, height, width,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
