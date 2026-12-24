import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    height,
    width,
    BLOCK: tl.constexpr,
):
    # x: [batch, channels, height, width] uint8
    # perm = permute(x, (0,2,3,1)) -> [batch, height, width, channels]
    # out = perm ^ roll(perm, shifts=1, dims=1)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1)%height, w]
    total = batch_size * height * width * channels
    num_progs = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK
    for base in range(start, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        c = offs % channels
        w = (offs // channels) % width
        h = (offs // (channels * width)) % height
        b = offs // (channels * width * height)

        # current: x[b, c, h, w]
        x_idx = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + x_idx, mask=mask, other=0)

        # previous in height: x[b, c, (h-1)%height, w]
        prev_h = (h - 1) % height
        x_prev_idx = ((b * channels + c) * height + prev_h) * width + w
        val_prev = tl.load(x_ptr + x_prev_idx, mask=mask, other=0)

        result = val ^ val_prev
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x,
            out,
            batch_size,
            channels,
            height,
            width,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
