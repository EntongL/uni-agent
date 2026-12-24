import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _split_smooth_l1_stack_kernel(
    X,
    R,
    OUT,
    split_size,
    SPLIT_COUNT,
    n_elem,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    total = 0.0
    for s in range(SPLIT_COUNT):
        base = pid.to(tl.int64) * split_size + s * n_elem
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + base + offs, mask=mask)
        r = tl.load(R + base + offs, mask=mask)
        d = tl.abs(x - r)
        loss = tl.where(d <= 1.0, 0.5 * d * d, d - 0.5)
        total += tl.sum(loss, axis=0)
    tl.store(OUT + pid, total)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = torch.split(x, self.split_size, dim=1)
        # Generate the same random reference values the reference operator uses,
        # in the exact same order (split then rand_like), so that the loss is
        # computed against identical targets.
        rands = [torch.rand_like(xi) for xi in x]
        out = torch.empty(len(x), dtype=x.dtype, device=x.device)

        SPLIT_COUNT = x[0].shape[1]
        n_elem = x[0].numel()
        BLOCK_SIZE = triton.next_power_of_2(n_elem)

        _split_smooth_l1_stack_kernel[(x[0].shape[0],)](
            x[0],
            rands[0],
            out,
            self.split_size,
            SPLIT_COUNT,
            n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
