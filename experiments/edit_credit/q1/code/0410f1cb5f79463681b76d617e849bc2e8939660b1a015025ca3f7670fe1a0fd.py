import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sigmoid_inplace_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < n_elements
    x = tl.load(X + block_offsets, mask=block_mask)
    xf = tl.floor(x)
    # sigmoid = 1 / (1 + exp(-x)); use fp32 exp for numeric stability then cast out
    xfl = xf.to(tl.float32)
    expt = tl.exp(-xfl)
    sig = (1.0 / (1.0 + expt)).to(x.dtype)
    tl.store(OUT + block_offsets, sig, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_sigmoid_inplace_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
