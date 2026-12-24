import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    height,
    width,
    BLOCK: tl.constexpr,
):
    # x layout: (batch, channels, height, width) uint8
    # permute to (batch, height, width, channels)
    # then bitwise_xor with roll(shifts=1, dims=1) on the permuted tensor
    # permuted index: out[b, h, w, c] = x[b, c, h, w]
    # roll along dim=1 (h): rolled[b, h, w, c] = out[b, (h-1) mod height, w, c]
    # result[b, h, w, c] = out[b, h, w, c] ^ out[b, (h-1) mod height, w, c]

    total = batch_size * height * width * channels
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for offset in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total

        c = idx % channels
        w = (idx // channels) % width
        h = (idx // (channels * width)) % height
        b = idx // (channels * width * height)

        # x[b, c, h, w]
        x_idx = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + x_idx, mask=mask, other=0)

        # previous h: (h - 1) mod height, avoiding negative modulo
        # if h == 0, prev_h = height - 1; else prev_h = h - 1
        prev_h = tl.where(h == 0, height - 1, h - 1)
        prev_x_idx = ((b * channels + c) * height + prev_h) * width + w
        prev_val = tl.load(x_ptr + prev_x_idx, mask=mask, other=0)

        result = val ^ prev_val
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        total = batch_size * height * width * channels
        BLOCK = 1024
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out, batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
