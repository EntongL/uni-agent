import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, channels, height, width, total, block_size: tl.constexpr):
    # reference: p = permute(x, (0,2,3,1))  -> p[b,h,w,c] = x[b,c,h,w]
    #            out = p ^ roll(p, shifts=1, dims=1)
    # roll along permuted dim 1 (height): neighbor h' = (h-1) mod height
    # out[b,h,w,c] = x[b,c,h,w] ^ x[b,c,(h-1)%height,w]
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

        h_prev = tl.where(h == 0, height - 1, h - 1)
        x_prev_idx = ((b * channels + c) * height + h_prev) * width + w
        val_prev = tl.load(x_ptr + x_prev_idx, mask=mask, other=0)

        tl.store(out_ptr + offs, val ^ val_prev, mask=mask)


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
