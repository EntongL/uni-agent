import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_dim1_tanh_kernel(x_ptr, out_ptr,
                             n_rows, height, width,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    x_base = x_ptr + row * (height * width)
    acc_val = -float("inf")
    acc_idx = 0
    for i in tl.range(0, height * width, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < height * width
        v = tl.load(x_base + offs, mask=mask, other=-float("inf"))
        blk_max = tl.max(tl.where(mask, v, -float("inf")), axis=0)
        if blk_max > acc_val:
            eq = (v == blk_max) & mask
            idx_in_block = tl.min(tl.where(eq, offs, height * width), axis=0)
            acc_val = blk_max
            acc_idx = idx_in_block
    idx = acc_idx.to(tl.float32)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    two_x = 2.0 * idx
    e = tl.exp(two_x)
    out = (e - 1.0) / (e + 1.0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (batch, dim1, height, width)
        batch = x.shape[0]
        dim1 = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        n_rows = batch * dim1
        x_flat = x.reshape(n_rows, height * width)
        out = torch.empty(n_rows, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        grid = (n_rows,)
        _argmax_dim1_tanh_kernel[grid](x_flat, out, n_rows, height, width,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(batch, dim1, 1, 1)


def get_inputs():
    batch_size, height, width = 16, 256, 256
    x = torch.randn(batch_size, 1, height, width)
    return [x]


def get_init_inputs():
    return []
