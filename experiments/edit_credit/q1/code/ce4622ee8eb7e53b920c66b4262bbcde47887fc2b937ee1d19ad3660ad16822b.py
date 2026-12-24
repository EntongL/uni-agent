import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_kernel(input_ptr, target_ptr, loss_ptr, N, dim, BLOCK_N: tl.constexpr):
    # input/target are [M, N]; dim is the reduction axis (1 here)
    # KLDivLoss with log_target=False, reduction='sum':
    # loss = sum(target * (log(target) - input))
    # element-wise: target * (log(target) - input)
    m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(input_ptr + m * N + cols, mask=mask, other=0.0)
    t = tl.load(target_ptr + m * N + cols, mask=mask, other=0.0)
    # log(target); target > 0 (exp of randn)
    lt = tl.log(t)
    elem = t * (lt - x)
    total = tl.sum(elem, axis=0)
    tl.store(loss_ptr, total)


@triton.jit
def _max_kernel(input_ptr, max_ptr, N, BLOCK_N: tl.constexpr):
    m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(input_ptr + m * N + cols, mask=mask, other=float('-inf'))
    tl.store(max_ptr + m, tl.max(x, axis=0))


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        M, N = input.shape
        max_values = torch.empty(M, device=input.device, dtype=input.dtype)
        loss = torch.empty((), device=input.device, dtype=input.dtype)
        BLOCK_N = 16
        _max_kernel[(M,)](input, max_values, N, BLOCK_N=BLOCK_N)
        _kl_div_loss_kernel[(1,)](input, target, loss, N, self.dim, BLOCK_N=BLOCK_N)
        return max_values, loss
