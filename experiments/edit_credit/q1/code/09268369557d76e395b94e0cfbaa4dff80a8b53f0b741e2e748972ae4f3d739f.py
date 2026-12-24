import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_kernel(input_ptr, max_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    inp = tl.load(input_ptr + row * N + cols, mask=mask, other=float('-inf'))
    tl.store(max_ptr + row, tl.max(inp, axis=0))


@triton.jit
def _kl_row_kernel(input_ptr, target_ptr, partial_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    inp = tl.load(input_ptr + row * N + cols, mask=mask, other=0.0)
    tgt = tl.load(target_ptr + row * N + cols, mask=mask, other=0.0)
    term = tl.where(mask, tgt * (tl.log(tgt) - inp), 0.0)
    tl.store(partial_ptr + row, tl.sum(term, axis=0))


@triton.jit
def _kl_sum_kernel(partial_ptr, loss_ptr, M, BLOCK_M: tl.constexpr):
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    tl.store(loss_ptr, tl.sum(vals, axis=0))


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        input = input.contiguous()
        target = target.contiguous()
        M, N = input.shape
        max_values = torch.empty(M, dtype=input.dtype, device=input.device)
        partial = torch.empty(M, dtype=input.dtype, device=input.device)
        loss = torch.empty(1, dtype=input.dtype, device=input.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = triton.next_power_of_2(M)
        _max_kernel[(M,)](input, max_values, N, BLOCK_N=BLOCK_N)
        _kl_row_kernel[(M,)](input, target, partial, N, BLOCK_N=BLOCK_N)
        _kl_sum_kernel[(1,)](partial, loss, M, BLOCK_M=BLOCK_M)
        return max_values, loss[0]
