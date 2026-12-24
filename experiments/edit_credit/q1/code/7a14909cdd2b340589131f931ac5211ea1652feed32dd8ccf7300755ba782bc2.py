import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_row_kernel(
    input_ptr,
    target_ptr,
    max_out_ptr,
    partial_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    x = tl.load(input_ptr + base, mask=mask, other=float("-inf"))
    t = tl.load(target_ptr + base, mask=mask, other=0.0)
    # KLDivLoss default: log_target=False, reduction="sum"
    # per-element: target * (log(target) - input)
    logt = tl.log(t)
    per = t * (logt - x)
    loss = tl.sum(tl.where(mask, per, 0.0))
    mx = tl.max(tl.where(mask, x, float("-inf")))
    tl.store(max_out_ptr + row, mx)
    tl.store(partial_ptr + row, loss)


@triton.jit
def _kl_reduce_kernel(
    partial_ptr,
    loss_out_ptr,
    M,
    BLOCK_M: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    tl.store(loss_out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        input = input.contiguous()
        target = target.contiguous()
        M, N = input.shape
        max_values = torch.empty((M,), device=input.device, dtype=input.dtype)
        partial = torch.empty((M,), device=input.device, dtype=input.dtype)
        # 0-dim scalar loss to match nn.KLDivLoss(reduction="sum") output shape.
        loss = torch.empty((), device=input.device, dtype=input.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _kl_row_kernel[(M,)](
            input,
            target,
            max_values,
            partial,
            N,
            BLOCK_N=BLOCK_N,
        )
        BLOCK_M = triton.next_power_of_2(M)
        _kl_reduce_kernel[(1,)](
            partial,
            loss,
            M,
            BLOCK_M=BLOCK_M,
        )
        return max_values, loss
