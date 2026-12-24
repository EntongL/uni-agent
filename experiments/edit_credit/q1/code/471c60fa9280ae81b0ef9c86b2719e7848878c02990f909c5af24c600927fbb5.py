import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_kernel(x_ptr, y_ptr, out_ptr, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # clone copy
    tl.store(y_ptr + offsets, x, mask=mask)
    lo = y > 0.5
    hi = y < 0.8
    res = tl.logical_and(lo, hi)
    tl.store(out_ptr + offsets, res, mask=mask)


def _logical_and_launch(x, y, out, BLOCK_SIZE=1024):
    total_elems = x.numel()
    n_programs = (total_elems + BLOCK_SIZE - 1) // BLOCK_SIZE
    _logical_and_kernel[(n_programs,)](x, y, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(torch.nn.Module):
    def __init__(self, random_seed):
        super().__init__()
        torch.manual_seed(random_seed)

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        total_elems = x.numel()
        n_programs = (total_elems + BLOCK_SIZE - 1) // BLOCK_SIZE
        _logical_and_kernel[(n_programs,)](x, y, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
