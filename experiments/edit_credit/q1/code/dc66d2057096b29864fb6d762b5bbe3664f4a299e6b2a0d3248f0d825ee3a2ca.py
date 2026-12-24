import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_argsort_kernel(x_ptr, out_ptr, input_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < input_size
    vals = tl.load(x_ptr + row * input_size + offs, mask=mask, other=float('inf'))
    vals = tl.abs(vals)
    # selection argsort: for each output position p, find the index of the
    # minimum among not-yet-selected elements (stable: smallest index wins ties).
    # We track selected via a running "removed" set using a large sentinel.
    # For stability and simplicity, at step p we pick argmin over all elements
    # whose index has not been chosen yet. We maintain a working copy of vals
    # and set chosen entries to +inf after selection.
    work = vals
    for p in range(0, BLOCK):
        # candidate mask: not yet chosen (work != inf) and valid
        cand = (work < float('inf')) & mask
        # value to compare: use work, but for ties prefer smaller index.
        # Build a composite key: work value, with index as tie-breaker.
        # Since work is float and index int, encode key = work * BIG + index
        # but work can be inf; handle by only considering cand.
        key = tl.where(cand, work, float('inf'))
        # argmin with stable tie-break: minimize (key, index).
        # Use: effective = key + index * eps where eps tiny relative to value gaps.
        # Simpler: find min value, then among equals pick min index.
        minval = tl.min(tl.where(cand, work, float('inf')))
        # indices achieving minval and cand
        is_min = cand & (work == minval)
        # smallest such index
        idx = tl.min(tl.where(is_min, offs, BLOCK))
        tl.store(out_ptr + row * input_size + p, idx.to(tl.int64))
        # mark chosen: set work at idx to inf
        work = tl.where(offs == idx, float('inf'), work)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        grid = (x.shape[0],)
        _abs_argsort_kernel[grid](x, out, self.input_size, BLOCK=self.input_size)
        return out
