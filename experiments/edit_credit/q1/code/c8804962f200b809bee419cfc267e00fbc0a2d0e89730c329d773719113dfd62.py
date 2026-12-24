import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, n_elements, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_elements
    # Collect the top-k values across the row, then nansum them.
    # We iterate over the row in blocks, tracking the k largest values seen.
    # Since k is small (16), keep a running list of the top-k.
    # Approach: load the whole row in blocks, find max each time, exclude it.
    # Simpler: gather all elements, sort via repeated max extraction.
    # For a row of n_elements, do k iterations of finding the max of remaining.
    total = tl.zeros((), dtype=tl.float32)
    # We need to track which elements have been "used". Use a mask approach:
    # On each iteration, find the max of elements not yet selected and not NaN.
    # We track selected elements by zeroing them out in a local copy.
    # Load the full row into registers (n_elements must fit).
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
    # Replace NaN with -inf so they are never selected as max
    vals = tl.where(tl.isnan(vals), float('-inf'), vals)
    for _ in tl.range(0, k):
        m = tl.max(vals)
        total += m
        # Remove one occurrence of the max
        vals = tl.where(vals == m, float('-inf'), vals)
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        n_elements = x.shape[1] * x.shape[2]
        out = torch.empty(batch_size, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n_elements)
        _topk_nansum_kernel[(batch_size,)](
            x, out, n_elements, self.k, BLOCK=BLOCK,
        )
        return out
