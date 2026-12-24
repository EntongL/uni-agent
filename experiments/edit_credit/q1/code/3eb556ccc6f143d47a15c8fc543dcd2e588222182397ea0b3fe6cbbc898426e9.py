import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, channels, height, width, total, block_size: tl.constexpr):
    # output shape: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    # linear output index: idx = ((b*height + h)*width + w)*channels + c
    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)
    for base in range(prog_id * block_size, total, num_progs * block_size):
        offs = base + tl.arange(0, block_size)
        mask = offs < total
        c = offs % channels
        bw = offs // channels
        w = bw % width
        bh = bw // width
        h = bh % height
        b = bh // height

        x_idx = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + x_idx, mask=mask, other=0)

        c_next = (c + 1) % channels
        x_next_idx = ((b * channels + c_next) * height + h) * width + w
        val_next = tl.load(x_ptr + x_next_idx, mask=mask, other=0)

        tl.store(out_ptr + offs, val ^ val_next, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        total = batch_size * height * width * channels
        block_size = 1024
        grid = (256,)
        _permute_xor_kernel[grid](x, out, channels, height, width, total, block_size=block_size)
        return out
