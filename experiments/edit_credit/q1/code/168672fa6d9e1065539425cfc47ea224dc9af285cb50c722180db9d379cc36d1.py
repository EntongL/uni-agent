import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # Output layout: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    # x layout: (batch, channels, height, width)
    # element index in x: ((b * channels + c) * height + h) * width + w

    total = batch_size * height * width * channels
    num_progs = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK
    step = num_progs * BLOCK

    for base in range(start, total, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        # decode output index (b, h, w, c)
        c = offs % channels
        hw = offs // channels
        w = hw % width
        h = (hw // width) % height
        b = hw // (width * height)

        # x index for (b, c, h, w)
        x_idx = ((b * channels + c) * height + h) * width + w
        # x index for (b, (c+1)%channels, h, w)
        c_next = (c + 1) % channels
        x_idx_next = ((b * channels + c_next) * height + h) * width + w

        val = tl.load(x_ptr + x_idx, mask=mask, other=0)
        val_next = tl.load(x_ptr + x_idx_next, mask=mask, other=0)
        result = val ^ val_next
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
