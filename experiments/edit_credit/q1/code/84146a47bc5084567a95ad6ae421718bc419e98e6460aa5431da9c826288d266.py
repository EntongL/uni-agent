import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width, BLOCK: tl.constexpr):
    # output layout: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    total = batch * height * width * channels
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)
    # each program handles consecutive blocks, stride exactly num_prog blocks
    # so tiles are disjoint and cover [0, total)
    for block_idx in range(pid, total // BLOCK, num_prog):
        offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose offs into (b, h, w, c)
        c = offs % channels
        tmp = offs // channels
        w = tmp % width
        tmp = tmp // width
        h = tmp % height
        b = tmp // height
        in_off = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + in_off, mask=mask, other=0)
        c2 = (c + 1) % channels
        in_off2 = ((b * channels + c2) * height + h) * width + w
        val2 = tl.load(x_ptr + in_off2, mask=mask, other=0)
        tl.store(out_ptr + offs, val ^ val2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](
            x, out, batch, channels, height, width,
            BLOCK=4096,
        )
        return out
