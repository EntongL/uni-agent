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
    hw_total,
    BLOCK: tl.constexpr,
):
    # x: [batch, channels, height, width] uint8
    # p = torch.permute(x, (0, 2, 3, 1))  -> p[b, h, w, c] = x[b, c, h, w]
    # out = torch.bitwise_xor(p, p.roll(shifts=1, dims=1))
    # out[b, h, w, c] = p[b, h, w, c] ^ p[b, (h+1)%height, w, c]
    #                = x[b, c, h, w] ^ x[b, c, (h+1)%height, w]
    hw_total_i = tl.cdiv(hw_total, 1)
    num_progs = tl.num_programs(0)
    for idx in range(0, hw_total_i, num_progs):
        hw = idx + tl.program_id(0)
        if hw < hw_total:
            b = hw // (height * width)
            rem = hw % (height * width)
            h = rem // width
            w = rem % width
            h_next = (h + 1) % height
            base = b * channels * height * width + w
            c = tl.arange(0, BLOCK)
            c_mask = c < channels
            vals = tl.load(x_ptr + base + (c * height + h) * width, mask=c_mask, other=0)
            rolled = tl.load(x_ptr + base + (c * height + h_next) * width, mask=c_mask, other=0)
            result = tl.where(c_mask, vals ^ rolled, 0)
            out_base = b * height * width * channels + rem * channels
            tl.store(out_ptr + out_base + c, result, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        hw_total = batch_size * height * width
        grid = (256,)
        _permute_xor_kernel[grid](
            x,
            out,
            batch_size,
            channels,
            height,
            width,
            hw_total,
            BLOCK=4,
        )
        return out
