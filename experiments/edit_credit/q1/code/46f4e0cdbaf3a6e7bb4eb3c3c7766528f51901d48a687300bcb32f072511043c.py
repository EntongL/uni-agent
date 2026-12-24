import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # load the whole row into registers (N is small: 128*128=16384, but we tile)
    # We'll do iterative max selection without mutation by tracking a "used" count.
    # Simpler: since K is small, repeatedly find max, then mask it out using a
    # running threshold with tie-breaking by index.
    total = tl.zeros([1], dtype=tl.float32)
    for i in tl.range(0, K):
        best = tl.full([1], -float('inf'), dtype=tl.float32)
        best_idx = tl.full([1], N, dtype=tl.int32)
        for start in tl.range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            v = tl.load(base + offs, mask=mask, other=-float('inf'))
            v = tl.where(tl.isnan(v), -float('inf'), v)
            # exclude already-selected index
            v = tl.where(offs == best_idx, -float('inf'), v)
            local_max = tl.max(v)
            local_argmax = tl.argmax(v, axis=0)
            # update best if local_max > best
            take = local_max > best
            best = tl.where(take, local_max, best)
            best_idx = tl.where(take, start + local_argmax, best_idx)
        total = total + best
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        N = x.shape[1] * x.shape[2]
        x2 = x.reshape(x.shape[0], N)
        _topk_nansum_kernel[(x.shape[0],)](x2, out, N, self.k, BLOCK=256)
        return out
