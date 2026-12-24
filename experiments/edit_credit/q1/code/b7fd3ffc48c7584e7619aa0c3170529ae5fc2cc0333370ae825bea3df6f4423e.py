import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, height, width,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x shape: (batch, CHANNELS, height, width)
    # out shape: (batch, height, width, CHANNELS)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%CHANNELS, h, w]
    # 2D grid: axis0 = h-blocks, axis1 = batch
    pid_h = tl.program_id(0)
    b = tl.program_id(1)
    h = pid_h * BLOCK
    if h >= height:
        return
    w = tl.arange(0, BLOCK)
    hw_mask = (h + w < height) & (w < width)
    base = b * CHANNELS * height * width
    for c in tl.static_range(CHANNELS):
        cur = tl.load(x_ptr + base + c * height * width + h * width + w, mask=hw_mask, other=0)
        nxt = tl.load(x_ptr + base + ((c + 1) % CHANNELS) * height * width + h * width + w, mask=hw_mask, other=0)
        tl.store(out_ptr + (b * height + h) * width * CHANNELS + w * CHANNELS + c,
                 cur ^ nxt, mask=hw_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, CHANNELS, height, width = x.shape
        out = torch.empty((batch_size, height, width, CHANNELS), dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = ((height + BLOCK - 1) // BLOCK, batch_size)
        _permute_bitwise_xor_kernel[grid](
            x, out, batch_size, height, width,
            CHANNELS=CHANNELS, BLOCK=BLOCK,
        )
        return out
