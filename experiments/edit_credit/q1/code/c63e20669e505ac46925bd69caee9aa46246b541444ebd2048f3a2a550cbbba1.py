import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triton_clamp_min(X, Y, MINV, N, BLOCK_SIZE: tl.constexpr):
    # y = clamp_min(x, min=MINV)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    y = tl.maximum(x, MINV)
    tl.store(Y + offs, y, mask=m)


@triton.jit
def _triton_eq_scalar(MINX, MASKV, N, BLOCK_SIZE: tl.constexpr):
    # bool_out = (min_x == MASKV)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(MINX + offs, mask=m, other=float("-inf"))
    eq = (x == MASKV)
    tl.store(MASKV + offs, eq, mask=m)


@triton.jit
def _triton_masked_select(X, MASKV, OUT, N, BLOCK_SIZE: tl.constexpr):
    # OUT[pid*BLOCK_SIZE + (cumsum(match)-match)] = x, where match = (x == MASKV).
    # OUT is a buffer of size N; the first (total matches) slots hold the result.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=float("-inf"))
    match = (x == MASKV)
    nb = tl.cumsum(match, 0) - match
    tl.store(OUT + (pid * BLOCK_SIZE + nb), x, mask=match)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        min_f = float(self.min_value)
        mask_f = float(self.mask_value)
        BLOCK_SIZE = 1024
        N = x.numel()
        x_flat = x.reshape(-1)
        x2d = x.reshape(x.shape[0], -1)

        # torch.clamp_min(x, min=self.min_value)
        y = torch.empty_like(x2d)
        _triton_clamp_min[(triton.cdiv(N, BLOCK_SIZE),)](
            x2d, y, min_f, N, BLOCK_SIZE=BLOCK_SIZE)

        # mask = x == self.mask_value
        mask = torch.empty((N,), dtype=torch.bool, device=x.device)
        _triton_eq_scalar[(triton.cdiv(N, BLOCK_SIZE),)](
            y, mask_f, N, BLOCK_SIZE=BLOCK_SIZE)

        # x = torch.masked_select(x, mask)
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        _triton_masked_select[(triton.cdiv(N, BLOCK_SIZE),)](
            y, mask_f, out, N, BLOCK_SIZE=BLOCK_SIZE)

        # length of the compaction result
        m_count = int(mask.sum().item())
        return out[:m_count]
