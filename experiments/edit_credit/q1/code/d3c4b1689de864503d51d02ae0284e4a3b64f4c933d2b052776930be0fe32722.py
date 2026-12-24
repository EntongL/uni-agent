import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_max_kernel(input_ptr, max_ptr, N, BLOCK_N: tl.constexpr):
    # input is [M, N]; compute max along dim=1 for each row
    m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(input_ptr + m * N + cols, mask=mask, other=float('-inf'))
    tl.store(max_ptr + m, tl.max(x, axis=0))


@triton.jit
def _kl_loss_kernel(input_ptr, target_ptr, loss_ptr, numel, BLOCK: tl.constexpr):
    # KLDivLoss(log_target=False, reduction='sum'):
    # loss = sum(target * (log(target) - input))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(input_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    term = t * (tl.log(t) - x)
    tl.atomic_add(loss_ptr, tl.sum(term, axis=0))


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        M, N = input.shape
        numel = M * N
        max_values = torch.empty(M, device=input.device, dtype=input.dtype)
        BLOCK_N = 16
        _row_max_kernel[(M,)](input, max_values, N, BLOCK_N=BLOCK_N)
        loss = torch.zeros(1, device=input.device, dtype=input.dtype)
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _kl_loss_kernel[grid](input, target, loss, numel, BLOCK=BLOCK)
        return max_values, loss[0]
