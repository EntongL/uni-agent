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
    total = batch_size * height * width * channels
    # out contiguous (B, H, W, C); o -> b, h, w, c
    # out[b,h,w,c] = x[b,c,h,w] ^ x[b,c,h,(w-1) mod width]
    # (permute(0,2,3,1) then roll(shifts=1, dims=1), which shifts along width)
    for base in range(pid * BLOCK, total, BLOCK * tl.num_programs(0)):
        o = base + tl.arange(0, BLOCK)
        mask = o < total
        c = o % channels
        w = (o // channels) % width
        hw = o // channels
        h = (hw // width) % height
        b = hw // (width * height)
        in_off = ((b * channels + c) * height + h) * width + w
        prev_w = tl.where(w == 0, width - 1, w - 1)
        prev_off = ((b * channels + c) * height + h) * width + prev_w
        val = tl.load(x_ptr + in_off, mask=mask, other=0).to(tl.int32)
        prev = tl.load(x_ptr + prev_off, mask=mask, other=0).to(tl.int32)
        tl.store(out_ptr + o, (val ^ prev).to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=torch.float32, device=x.device)
        total = batch_size * height * width * channels
        BLOCK = 1024
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
