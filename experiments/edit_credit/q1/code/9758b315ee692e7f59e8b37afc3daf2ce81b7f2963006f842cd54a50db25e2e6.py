import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width, BLOCK: tl.constexpr):
    # Reference operator:
    #   p   = permute(x, (0, 2, 3, 1))        -> p[b,h,w,c] = x[b,c,h,w]
    #   out = bitwise_xor(p, roll(p, 1, 1))   -> out[b,h,w,c] = p[b,h,w,c] ^ p[b,h,w-1,c]
    #
    # out has shape (batch, height, width, channels).  Linear index:
    #   idx = ((b*height + h)*width + w)*channels + c
    # out[b,h,w,c] = x[b,c,h,w] ^ x[b,c,h,w-1]   (w wraps at width)
    total = batch * channels * height * width
    for base in range(0, total, BLOCK * tl.num_programs(0)):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        w = (idx // channels) % width
        h = (idx // (channels * width)) % height
        b = idx // (channels * width * height)
        prev_w = tl.where(w == 0, width - 1, w - 1)
        # x layout (batch, channels, height, width)
        x_off = ((b * channels + c) * height + h) * width + w
        x_prev_off = ((b * channels + c) * height + h) * width + prev_w
        v = tl.load(x_ptr + x_off, mask=mask, other=0)
        pv = tl.load(x_ptr + x_prev_off, mask=mask, other=0)
        tl.store(out_ptr + idx, v ^ pv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=torch.uint8, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, batch, channels, height, width, BLOCK=1024,
        )
        return out
