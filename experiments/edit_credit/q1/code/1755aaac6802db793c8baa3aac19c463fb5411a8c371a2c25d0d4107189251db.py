import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    total,
    BLOCK: tl.constexpr,
):
    # x layout: (batch, channels, height, width)  contiguous
    # perm = torch.permute(x, (0,2,3,1))  -> logical (B, H, W, C)
    # y = bitwise_xor(perm, perm.roll(shifts=1, dims=1))
    # roll along dim1 (height) by +1: y[b,h,w,c] = perm[b,h,w,c] ^ perm[b,(h-1)%H,w,c]
    total_hw = height * width

    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        # iterate over logical (B, H, W, C)
        c = idx % channels
        hw = idx // channels
        w = hw % width
        h = hw // width
        b = idx // total_hw

        offset = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + offset, mask=mask, other=0)

        prev_h = (h - 1) % height
        prev_offset = ((b * channels + c) * height + prev_h) * width + w
        prev_val = tl.load(x_ptr + prev_offset, mask=mask, other=0)

        result = val ^ prev_val
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        total = batch_size * height * width * channels
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            total,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
