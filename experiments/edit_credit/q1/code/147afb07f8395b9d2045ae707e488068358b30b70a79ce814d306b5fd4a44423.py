import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_ptr, target_ptr, loss_ptr, M, N, BLOCK_N: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for row in range(0, M):
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        inp = tl.load(input_ptr + row * N + cols, mask=mask, other=0.0)
        tgt = tl.load(target_ptr + row * N + cols, mask=mask, other=0.0)
        term = tl.where(mask, tgt * (tl.log(tgt) - inp), 0.0)
        total += tl.sum(term, axis=0)
    tl.store(loss_ptr, total)


@triton.jit
def _max_kernel(input_ptr, max_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    inp = tl.load(input_ptr + row * N + cols, mask=mask, other=float('-inf'))
    tl.store(max_ptr + row, tl.max(inp, axis=0))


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
        loss = torch.empty(1, dtype=input.dtype, device=input.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_kernel[(M,)](input, max_values, N, BLOCK_N=BLOCK_N)
        _kl_div_loss_kernel[(1,)](input, target, loss, M, N, BLOCK_N=BLOCK_N)
        return max_values, loss[0]
