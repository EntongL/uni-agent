import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, height, width, total, BLOCK: tl.constexpr):
    # x: [batch, channels, height, width]  (uint8)
    # out: [batch, height, width, channels]
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1+height) % height, w]
    num_progs = tl.num_programs(0)
    for tile in range(0, total, num_progs * BLOCK):
        offs = tile + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total

        c = offs % 3
        hw = offs // 3
        w = hw % width
        bh = hw // width
        h = bh % height
        b = bh // height

        h_prev = (h - 1 + height) % height

        in_base = b * (3 * height * width)
        val = tl.load(x_ptr + in_base + c * height * width + h * width + w, mask=mask, other=0)
        prev = tl.load(x_ptr + in_base + c * height * width + h_prev * width + w, mask=mask, other=0)

        result = val ^ prev
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        total = batch * height * width * channels
        BLOCK = 1024
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, height, width, total, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
