import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_single(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Single program performs the full global floor+max reduction by looping
    # over tiles of the flattened input. One launch, no cross-program sync.
    acc = float("-inf")
    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, n_elements, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_elements
        xv = tl.load(X + idx, mask=mask)
        xvf = tl.floor(xv)
        xvf = tl.where(mask, xvf, float("-inf"))
        bm = tl.max(xvf, 0)
        acc = tl.maximum(acc, bm)
    tl.store(OUT, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)

        # Fixed tile; the internal loop generalises to any input size.
        BLOCK_SIZE = 1024
        _floor_max_single[(1,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
