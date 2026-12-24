import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(X, Y, MINV, N, BLOCK_SIZE: tl.constexpr):
    # y = clamp_min(x, min=MINV)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=float("-inf"))
    y = tl.maximum(x, MINV)
    tl.store(Y + offs, y, mask=m)


@triton.jit
def _eq_scalar_kernel(MINX, MASKV, N, BLOCK_SIZE: tl.constexpr):
    # bool_out = (min_x == MASKV)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(MINX + offs, mask=m, other=float("-inf"))
    eq = (x == MASKV).to(tl.int8)
    tl.store(MASKV + offs, eq, mask=m)


@triton.jit
def _count_kernel(MASKV, CNT, N, BLOCK_SIZE: tl.constexpr):
    # total number of true entries in the boolean mask
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    v = tl.load(MASKV + offs, mask=m, other=0).to(tl.int32)
    tl.atomic_add(CNT, tl.sum(v, 0))


@triton.jit
def _masked_select_kernel(MINX, MASKV, OUT, N, BLOCK_SIZE: tl.constexpr):
    # OUT[pid*BLOCK_SIZE + (cumsum(mask)-mask)] = x where mask=(x==MASKV).
    # OUT is a buffer of size N; the first (total matches) slots hold the result.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(MINX + offs, mask=m, other=float("-inf"))
    match = (x == MASKV).to(tl.int8)
    nb = tl.cumsum(match, 0) - match
    tl.store(OUT + (pid * BLOCK_SIZE + nb), x, mask=match > 0)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        device = x.device
        dtype = x.dtype
        min_f = float(self.min_value)
        mask_f = float(self.mask_value)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        # torch.clamp_min(x, min=self.min_value)
        y = torch.empty((N,), dtype=dtype, device=device)
        _clamp_min_kernel[grid](x_flat, y, min_f, N, BLOCK_SIZE=BLOCK_SIZE)

        # mask = x == self.mask_value
        mask = torch.empty((N,), dtype=torch.int8, device=device)
        _eq_scalar_kernel[grid](y, mask_f, N, BLOCK_SIZE=BLOCK_SIZE)

        # M = number of matches (for the exact-length output)
        cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        _count_kernel[grid](mask, cnt, N, BLOCK_SIZE=BLOCK_SIZE)
        M = int(cnt[0].item())

        # x = torch.masked_select(x, mask)
        out = torch.empty((N,), dtype=dtype, device=device)
        _masked_select_kernel[grid](y, mask_f, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out[:M]
