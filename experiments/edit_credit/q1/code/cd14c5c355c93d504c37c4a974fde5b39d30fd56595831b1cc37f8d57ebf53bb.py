import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _kl_kernel(x_ptr, silu_out_ptr, target_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask)
    silu_x = tl.load(silu_out_ptr + row * N + offs, mask=mask)
    t = tl.load(target_ptr + row * N + offs, mask=mask)
    loss_val = t * (tl.log(x) - silu_x)
    tl.store(out_ptr + row * N + offs, loss_val, mask=mask)


@triton.jit
def _batchmean_kernel(loss_buf, result_ptr, total, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(loss_buf + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.atomic_add(result_ptr, s / M)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        M, N = x.shape
        total = M * N
        silu_out = torch.empty_like(x)
        loss_buf = torch.empty_like(x)
        result = torch.zeros(1, device=x.device, dtype=x.dtype)

        _silu_kernel[(total,)](x, silu_out, total, BLOCK=1024)
        _kl_kernel[(M, triton.cdiv(N, 128))](x, silu_out, target, loss_buf, M, N, BLOCK=128)
        _batchmean_kernel[(triton.cdiv(total, 1024),)](loss_buf, result, total, M, BLOCK=1024)

        return result[0]
