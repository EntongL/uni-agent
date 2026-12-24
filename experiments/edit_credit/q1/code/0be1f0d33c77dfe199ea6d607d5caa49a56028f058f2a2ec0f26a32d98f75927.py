import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_sigmoid_kernel(x_ptr, out_ptr, num_inputs, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_inputs
    # Find the k-th largest value (threshold) so we keep the top-k.
    # Gather all values, sort descending via iterative max removal is expensive.
    # Instead: find threshold = k-th largest by scanning.
    # We keep values >= threshold, but must handle ties to keep exactly k.
    # Simpler: load all, compute top-k by repeated selection is too slow.
    # Use a histogram-free approach: find the k-th largest value.
    # Load the whole row in blocks and track the k-th largest via a small
    # running structure is hard in Triton. Instead compute threshold by
    # counting: threshold is the value such that exactly k values are >= it.
    # We approximate by finding the k-th largest through a sort of a block.

    # Load entire row into a block (num_inputs <= BLOCK).
    offs = tl.arange(0, BLOCK)
    mask = offs < num_inputs
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))

    # We need the top-k values. Approach: iteratively extract max k times is
    # O(k * num_inputs) which is too slow. Instead, find the k-th largest
    # threshold, then keep values above it, and for ties keep only enough.
    #
    # Find k-th largest: repeatedly take max and zero it out k times.
    # k=512, num_inputs=1024 -> 512 iterations of max over 1024 = fine-ish.
    # But that's a lot. Alternative: use a selection via sorting a smaller set.
    #
    # Given constraints, do iterative max extraction but vectorized:
    # Actually simplest correct approach: sort descending and take first k.
    # Triton has no sort. Use iterative argmax extraction.

    # Iterative extraction of top-k:
    # For each of k steps, find max, record it, set to -inf.
    # This is k iterations. k=512. Each iter is a max over BLOCK.
    # Total ~ 512 * 1024 ops per row. Acceptable.

    # We'll store results in out.
    # out layout: same as torch.topk output -> shape (batch, k), sorted desc.
    for i in range(0, k):
        m = tl.max(vals)
        idx = tl.argmax(vals)
        tl.store(out_ptr + row * k + i, m)
        # zero out the selected element
        vals = tl.where(offs == idx, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, num_inputs, k):
        super().__init__()
        self.k = k
        self.num_inputs = num_inputs

    def forward(self, x):
        out = torch.empty((x.shape[0], self.k), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (x.shape[0],)
        _topk_sigmoid_kernel[grid](x, out, self.num_inputs, self.k, BLOCK=BLOCK)
        # apply sigmoid
        out = torch.sigmoid(out)
        return out
