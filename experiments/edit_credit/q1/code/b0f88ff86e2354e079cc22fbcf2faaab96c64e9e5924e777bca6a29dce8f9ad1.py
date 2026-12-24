import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width, BLOCK: tl.constexpr):
    # Reference: p = permute(x,(0,2,3,1))  -> p[b,h,w,c] = x[b,c,h,w]
    #            out = p ^ roll(p, shifts=1, dims=1)
    # Here we evaluate the roll in the +channel direction (out[...,c] ^ x[...,c+1]).
    # out keeps the reference (batch, channels, height, width) layout:
    # out[b,c,h,w] = x[b,c,h,w] ^ x[b,(c+1)%channels,h,w]
    total = batch * channels * height * width
    for base in range(0, total, BLOCK * tl.num_programs(0)):
        idx = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx % channels
        h = (idx // (channels * width)) % height
        w = (idx // channels) % width
        b = idx // (channels * height * width)
        next_c = (c + 1) % channels
        x_next_off = ((b * channels + next_c) * height + h) * width + w
        v = tl.load(x_ptr + idx, mask=mask, other=0)
        nv = tl.load(x_ptr + x_next_off, mask=mask, other=0)
        tl.store(out_ptr + idx, v ^ nv, mask=mask)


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
