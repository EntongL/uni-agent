import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, scalar, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Sort using selection sort. To handle duplicates, we track how many
    # times each value has been "used" by adding a tiny unique offset per index.
    # Add a small epsilon * index to break ties uniquely.
    eps = 1e-6
    keyed = vals + eps * idx
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    remaining_keyed = keyed
    for i in range(N):
        cur_min_key = tl.min(remaining_keyed)
        # recover the original value from the keyed value
        # The keyed value at the min position: find which index has this key
        # We can recover: original = keyed - eps * idx_at_min
        # But we don't directly know idx_at_min. Instead, store the original vals
        # alongside. Alternative: just track the min of original vals where
        # keyed == cur_min_key.
        # Simpler: the min keyed value corresponds to exactly one index.
        # original_val = cur_min_key - eps * (index of min)
        # We can find the index: it's the idx where keyed == cur_min_key
        min_idx = tl.min(tl.where(remaining_keyed == cur_min_key, idx, BLOCK))
        cur_val = cur_min_key - eps * min_idx
        result = tl.where(idx == i, cur_val, result)
        # remove this element
        remaining_keyed = tl.where(remaining_keyed == cur_min_key, float('inf'), remaining_keyed)
    tl.store(Out + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 16
        while block < n:
            block *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        return out
