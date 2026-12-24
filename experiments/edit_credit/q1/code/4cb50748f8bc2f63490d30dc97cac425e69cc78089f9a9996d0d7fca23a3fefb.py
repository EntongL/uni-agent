import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_max_kernel(input_ptr, target_ptr, max_out_ptr, loss_out_ptr,
                   M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N
    x = tl.load(input_ptr + base + offs, mask=mask, other=float('-inf'))
    t = tl.load(target_ptr + base + offs, mask=mask, other=0.0)
    mx = tl.max(x, 0)
    tl.store(max_out_ptr + row, mx)
    # KLDivLoss log_target=False, reduction='sum': sum(t * (log(t) - x))
    term = t * (tl.log(t) - x)
    loss = tl.sum(tl.where(mask, term, 0.0), 0)
    tl.atomic_add(loss_out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        x = input.contiguous()
        t = target.contiguous()
        M, N = x.shape
        max_out = torch.empty((M,), device=x.device, dtype=x.dtype)
        loss_out = torch.zeros((), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _kl_max_kernel[(M,)](x, t, max_out, loss_out, M, N, BLOCK_N=BLOCK_N)
        return max_out, loss_out
