import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # Reference:
    #   y = permute(x, (0,2,3,1))  -> shape (batch, height, width, channels)
    #   out = y ^ roll(y, shifts=1, dims=1)  -> roll along height (dim 1)
    #
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1+height)%height, w]
    #
    # x layout: (batch, channels, height, width)
    # x index: ((b * channels + c) * height + h) * width + w

    total = batch_size * height * width * channels
    num_progs = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK
    step = num_progs * BLOCK

    for base in range(start, total, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        # decode output index (b, h, w, c) from linear index in (batch, height, width, channels)
        c = offs % channels
        bhw = offs // channels
        w = bhw % width
        bh = bhw // width
        h = bh % height
        b = bh // height

        # x index for (b, c, h, w)
        x_idx = ((b * channels + c) * height + h) * width + w
        # x index for (b, c, (h-1+height)%height, w)  -- the rolled value
        h_prev = (h - 1 + height) % height
        x_idx_prev = ((b * channels + c) * height + h_prev) * width + w

        val = tl.load(x_ptr + x_idx, mask=mask, other=0)
        val_prev = tl.load(x_ptr + x_idx_prev, mask=mask, other=0)
        result = val ^ val_prev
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
