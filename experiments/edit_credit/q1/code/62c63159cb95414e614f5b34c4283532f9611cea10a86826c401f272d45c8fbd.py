import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_kernel(x_ptr, target_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // tl.cdiv(N, BLOCK)
    col = pid % tl.cdiv(N, BLOCK)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + row * N + offs, mask=mask, other=0.0)
    silu_x = x * tl.sigmoid(x)
    # KLDivLoss log_target=False: loss = target * (log(input) - input)
    # input = silu_x; clamp to avoid log(0) or log(negative)
    safe = tl.maximum(silu_x, 1e-38)
    elem = t * (tl.log(safe) - silu_x)
    tl.store(out_ptr + row * N + offs, elem, mask=mask)


@triton.jit
def _reduce_kernel(out_ptr, result_ptr, total, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(out_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.atomic_add(result_ptr, s / M)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        M, N = x.shape
        total = M * N
        buf = torch.empty_like(x)
        result = torch.zeros(1, device=x.device, dtype=x.dtype)
        _silu_kl_kernel[(M * triton.cdiv(N, 128),)](x, target, buf, M, N, BLOCK=128)
        _reduce_kernel[(triton.cdiv(total, 1024),)](buf, result, total, M, BLOCK=1024)
        return result[0]
