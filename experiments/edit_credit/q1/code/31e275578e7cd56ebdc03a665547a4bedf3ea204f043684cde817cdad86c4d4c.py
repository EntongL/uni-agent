import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(input_ptr, target_ptr, max_ptr, loss_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    inp = tl.load(input_ptr + row * N + cols, mask=mask, other=float('-inf'))
    tgt = tl.load(target_ptr + row * N + cols, mask=mask, other=0.0)
    tl.store(max_ptr + row, tl.max(inp, axis=0))
    term = tl.where(mask, tgt * (tl.log(tgt) - inp), 0.0)
    tl.atomic_add(loss_ptr, tl.sum(term, axis=0))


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
        loss = torch.zeros(1, dtype=input.dtype, device=input.device)
        BLOCK_N = triton.next_power_of_2(N)
        _fused_kernel[(M,)](input, target, max_values, loss, M, N, BLOCK_N=BLOCK_N)
        return max_values, loss[0]
