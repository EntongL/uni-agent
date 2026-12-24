import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = batch_size * channels * height * width
    # out is contiguous with element (b,c,h,w)
    #   = x[b,c,h,w] ^ x[b,c,(h-1) mod height, w]
    # (matches permute(0,2,3,1) then roll(shifts=1, dims=1) in contiguous layout)
    for base in range(pid * BLOCK, total, BLOCK * tl.num_programs(0)):
        o = base + tl.arange(0, BLOCK)
        mask = o < total
        w = o % width
        hw = o // width
        h = (hw % height)
        bc = hw // height
        c = bc % channels
        b = bc // channels
        in_off = o
        prev_h = tl.where(h == 0, height - 1, h - 1)
        prev_off = ((b * channels + c) * height + prev_h) * width + w
        val = tl.load(x_ptr + in_off, mask=mask, other=0)
        prev = tl.load(x_ptr + prev_off, mask=mask, other=0)
        tl.store(out_ptr + o, val ^ prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        total = batch_size * channels * height * width
        BLOCK = 1024
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
