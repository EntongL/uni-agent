import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sigmoid_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0)
    blk_offs = base * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_ptrs = X + blk_offs
    x_mask = blk_offs < total_elements
    vals = tl.load(x_ptrs, mask=x_mask)
    fl = tl.floor(vals)
    sig = tl.sigmoid(fl)
    tl.store(Y + blk_offs, sig, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        X = x.contiguous().view(-1)
        out_size = X.numel()
        y = torch.empty_like(X)
        BLOCK_SIZE = 256
        grid = ((out_size + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _floor_sigmoid_kernel[grid](X, y, out_size, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
