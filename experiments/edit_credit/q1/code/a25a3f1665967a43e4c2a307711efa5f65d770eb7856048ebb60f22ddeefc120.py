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
    total,
    BLOCK: tl.constexpr,
):
    # x: [batch, channels, height, width] uint8
    # out[b, c, h, w] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    total_i = tl.cdiv(total, 1)
    num_progs = tl.num_programs(0)
    for idx in range(0, total_i, num_progs):
        i = idx + tl.program_id(0)
        if i < total:
            w = i % width
            h = (i // width) % height
            b = (i // (width * height)) % batch_size
            base = b * channels * height * width + h * width + w
            c = tl.arange(0, BLOCK)
            c_mask = c < channels
            vals = tl.load(x_ptr + base + c * height * width, mask=c_mask, other=0)
            rc = (c + 1) % channels
            rolled = tl.load(x_ptr + base + rc * height * width, mask=c_mask, other=0)
            result = tl.where(c_mask, vals ^ rolled, 0)
            tl.store(out_ptr + base + c * height * width, result, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty_like(x)
        total = batch_size * channels * height * width
        grid = (256,)
        _permute_xor_kernel[grid](
            x,
            out,
            batch_size,
            channels,
            height,
            width,
            total,
            BLOCK=4,
        )
        return out
