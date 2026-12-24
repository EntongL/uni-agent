import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(x_ptr, out_ptr,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)
    row_mask = offs_m < M
    inf_val = tl.full((), float("inf"), dtype=x_ptr.dtype.element_ty)

    for n0 in range(0, N, BLOCK_N):
        col_mask = (n0 + offs_n) < N
        mask = row_mask[:, None] & col_mask[None, :]
        x_ptrs = x_ptr + offs_m[:, None] * N + (n0 + offs_n)[None, :]
        x = tl.load(x_ptrs, mask=mask, other=0.0)

        # Mask non-finite values (NaN and Inf) out so they are treated as 0,
        # matching torch.nansum semantics. NaN: x != x; Inf: |x| == inf.
        finite = (x == x) & (tl.abs(x) != inf_val)
        x = tl.where(finite, x, 0.0)
        acc += tl.sum(x, axis=1)

    out_ptrs = out_ptr + offs_m
    tl.store(out_ptrs, acc, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        # Replicate torch.reshape(x, self.new_shape) without torch tensor ops:
        # a reshape is a pure view, so the contiguous flat layout is unchanged.
        # Resolve the 2D (M, N) shape from self.new_shape (which may hold a -1)
        # using only scalar index math, then run the row-wise NaN-sum in Triton.
        s0 = self.new_shape[0]
        s1 = self.new_shape[1]
        total = x.numel()
        if s0 == -1:
            M = total // s1
            N = s1
        elif s1 == -1:
            M = s0
            N = total // s0
        else:
            M = s0
            N = s1

        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 256
        grid = (triton.cdiv(M, BLOCK_M),)
        _nansum_row_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
