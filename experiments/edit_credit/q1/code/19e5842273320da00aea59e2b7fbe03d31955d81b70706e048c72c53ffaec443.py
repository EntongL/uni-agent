import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(
    x_ptr,        # (B, IS)
    idx_ptr,      # (B, NC)
    src_ptr,      # (B, NC)
    out_ptr,      # (B, IS)
    IS,           # input_size (runtime)
    NC: tl.constexpr,   # num_classes (compile-time)
    THRESH: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    b = tl.program_id(0)
    j_block = tl.program_id(1)
    j_off = j_block * BLOCK_J + tl.arange(0, BLOCK_J)
    j_mask = j_off < IS

    x_row = x_ptr + b * IS
    xv = tl.load(x_row + j_off, mask=j_mask, other=0.0)
    # PyTorch softplus(beta=1, threshold=THRESH): where(xv>THRESH, xv, log(1+exp(xv)))
    sp = tl.where(xv > THRESH, xv, tl.log(1.0 + tl.exp(xv)))
    result = sp

    idx_row = idx_ptr + b * NC
    src_row = src_ptr + b * NC
    for c in tl.static_range(NC):
        idx_c = tl.load(idx_row + c)
        src_c = tl.load(src_row + c)
        match = (j_off == idx_c) & j_mask
        result = tl.where(match, src_c, result)

    tl.store(out_ptr + b * IS + j_off, result, mask=j_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        B, IS = x.shape
        NC = self.num_classes
        out = torch.empty_like(x)
        BLOCK_J = 128
        grid = (B, triton.cdiv(IS, BLOCK_J))
        _softplus_scatter_kernel[grid](
            x, indices, src, out,
            IS,
            NC=NC,
            THRESH=20,
            BLOCK_J=BLOCK_J,
        )
        return out
