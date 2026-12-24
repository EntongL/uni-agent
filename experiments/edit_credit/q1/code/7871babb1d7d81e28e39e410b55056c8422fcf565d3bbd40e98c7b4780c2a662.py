import torch
import triton
import triton.language as tl


@triton.jit
def _add_scalar_kernel(X, Out, scalar, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, x + scalar, mask=mask)


@triton.jit
def _selection_sort_kernel(Values, Out, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(Values + offs, mask=mask, other=float("inf"))
    for i in range(0, N):
        idx_i = tl.full((), i, tl.int32)
        sel_i = offs == idx_i
        cur = tl.where(sel_i, v, float("inf"))
        # find the minimum value among remaining positions (index >= i)
        valid = (offs >= idx_i) & mask
        minv = tl.min(tl.where(valid, v, float("inf")))
        # candidate index: smallest index >= i whose value equals minv
        cand = (offs >= idx_i) & mask & (v == minv)
        cand_idx = tl.min(tl.where(cand, offs, BLOCK_SIZE))
        # place minv at position i
        v = tl.where(sel_i, minv, v)
        # remove it from its original position (only if different)
        v = tl.where((offs == cand_idx) & (cand_idx != idx_i), float("inf"), v)
    tl.store(Out + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        scalar = self.scalar
        if isinstance(scalar, torch.Tensor):
            scalar = scalar.item()
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        dev = x.device
        out = torch.empty_like(x)
        if N > 0:
            BLOCK = triton.next_power_of_2(N)
            grid = (triton.cdiv(N, BLOCK),)
            _add_scalar_kernel[grid](x, out, scalar, N, BLOCK_SIZE=BLOCK)
            _selection_sort_kernel[(1,)](out, out, N, BLOCK_SIZE=BLOCK)
        return out.reshape(shape)
