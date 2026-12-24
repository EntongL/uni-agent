import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, target_ptr, out_ptr, n_x, n_target,
                 BLOCK_X: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    x_start = pid * BLOCK_X
    x_offs = x_start + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n_x
    x_vals = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)

    found = tl.zeros([BLOCK_X], dtype=tl.int1)
    t_start = 0
    while t_start < n_target:
        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_target
        t_vals = tl.load(target_ptr + t_offs, mask=t_mask, other=0.0)
        eq = (x_vals[:, None] == t_vals[None, :]) & t_mask[None, :]
        found = found | tl.max(eq.to(tl.int1), axis=1)
        t_start += BLOCK_T

    tl.store(out_ptr + x_offs, found.to(tl.int8), mask=x_mask)


@triton.jit
def _mse_kernel(x_ptr, target_ptr, out_ptr, n_x, n_target,
                BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    start = 0
    while start < n_x:
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_x
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = x - t
        acc += d * d
        start += BLOCK
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        n_x = x.numel()
        n_target = target.numel()
        dev = x.device

        out = torch.empty(x.shape, dtype=torch.bool, device=dev)
        BLOCK_X = 128
        BLOCK_T = 256
        grid = (triton.cdiv(n_x, BLOCK_X),)
        _isin_kernel[grid](x, target, out, n_x, n_target,
                           BLOCK_X=BLOCK_X, BLOCK_T=BLOCK_T)

        total = torch.empty((), dtype=torch.float32, device=dev)
        BLOCK = 1024
        _mse_kernel[(1,)](x, target, total, n_x, n_target, BLOCK=BLOCK)
        loss = total / n_x
        return out, loss
