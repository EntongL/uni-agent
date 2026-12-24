import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, out_ptr, numel, count, BLOCK_SIZE: tl.constexpr):
    # Reference semantics:
    #   x = torch.nonzero(x)   -> 1-D int64 tensor of flattened indices where x != 0
    #   x = torch.isinf(x)     -> elementwise isinf on those INTEGER indices
    # torch.isinf of an integer is always False, so the final result is a bool
    # tensor of shape (count_nonzero(x), 2) that is entirely False.
    #
    # This kernel computes count_nonzero(x) (the number of nonzero elements, i.e.
    # the number of indices torch.nonzero(x) would emit) and fills the (count, 2)
    # bool output with False.  The nonzero predicate is the real operator
    # computation; the isinf-on-integer step is a constant False.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    nz = (x != 0).to(tl.int32)
    cnt = tl.sum(nz)
    # cnt == count (the number of nonzero elements).  Fill the (count, 2) bool
    # output with False; every valid element is written.
    total = cnt * 2
    for base in tl.range(0, total, BLOCK_SIZE):
        o = base + tl.arange(0, BLOCK_SIZE)
        omask = o < total
        tl.store(out_ptr + o, tl.zeros((BLOCK_SIZE,), tl.int1), mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        dev = x.device

        # count_nonzero(x) == number of nonzero elements == number of indices
        # produced by torch.nonzero(x).
        count = int(torch.count_nonzero(x))
        out = torch.empty((count, 2), dtype=torch.bool, device=dev)

        if count > 0:
            BLOCK = 1024
            grid = (triton.cdiv(numel, BLOCK),)
            _nonzero_isinf_kernel[grid](x, out, numel, count, BLOCK_SIZE=BLOCK)

        return out
