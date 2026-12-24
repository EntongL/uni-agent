import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(x_ptr, y_ptr, N_TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL
    x = tl.load(x_ptr + offs, mask=mask)
    infm = tl.isinf(x)
    res = tl.where(infm, 0.0, x)
    tl.store(y_ptr + offs, res, mask=mask)


def _launch(x, y, numel, BLOCK_SIZE=1024):
    grid = (triton.cdiv(numel, BLOCK_SIZE),)
    _isinf_masked_fill_kernel[grid](x, y, numel, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        if numel == 0:
            return x.clone()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        if numel <= BLOCK_SIZE:
            BLOCK_SIZE = max(1, 1 << (numel - 1).bit_length())
        _launch(x, y, numel, BLOCK_SIZE)
        return y
