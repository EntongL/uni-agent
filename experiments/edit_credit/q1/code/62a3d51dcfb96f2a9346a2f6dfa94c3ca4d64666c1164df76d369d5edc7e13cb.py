import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sigmoid_kernel(x_ptr, o_ptr, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < total_elems
    vals = tl.load(x_ptr + block_offsets, mask=block_mask)
    fv = tl.floor(vals)
    sig = tl.sigmoid(fv)
    tl.store(o_ptr + block_offsets, sig, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _floor_sigmoid_kernel[grid](x, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
