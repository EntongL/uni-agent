import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # output shape: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    pid = tl.program_id(0)
    # total output elements = batch * height * width * channels
    # linear index over (b, h, w, c)
    total = batch_size * height * width * channels
    for off in range(0, total, BLOCK * tl.num_programs(0)):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        hw = idx // channels
        w = hw % width
        h = (hw // width) % height
        b = hw // (width * height)
        # x layout: (b, c, h, w) contiguous
        x_idx = ((b * channels + c) * height + h) * width + w
        x_val = tl.load(x_ptr + x_idx, mask=mask, other=0)
        c_next = (c + 1) % channels
        x_next_idx = ((b * channels + c_next) * height + h) * width + w
        x_next_val = tl.load(x_ptr + x_next_idx, mask=mask, other=0)
        result = x_val ^ x_next_val
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
