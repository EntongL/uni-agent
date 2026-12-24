import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, alpha_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    a = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x >= 0, x, a * x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _norm_kernel(y_ptr, partial_ptr, total, BLOCK_SIZE: tl.constexpr):
    # Each of the fixed grid programs loops tiles with tl.num_programs(0) and
    # stores its partial sum of squares.
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, total, step * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(y * y)
    tl.store(partial_ptr + pid, acc)


@triton.jit
def _finalize_kernel(partial_ptr, out_ptr, total, NPART, BLOCK_SIZE: tl.constexpr):
    # Reduce partials to the global scalar 1/sqrt(sum), then broadcast to `total`.
    pid = tl.program_id(0)
    pidx = tl.arange(0, BLOCK_SIZE)
    pmask = pidx < NPART
    partials = tl.load(partial_ptr + pidx, mask=pmask, other=0.0).to(tl.float32)
    total_norm = tl.sum(partials)
    val = 1.0 / tl.sqrt(total_norm)

    if pid == 0:
        for start in range(0, total, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < total
            tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        alpha = self.prelu.weight
        total = x.numel()
        y = torch.empty_like(x)
        _prelu_kernel[(triton.cdiv(total, 1024),)](x, alpha, y, total, BLOCK_SIZE=1024)

        out = torch.empty_like(x)
        nprog = 256
        partial = torch.empty(nprog, device=x.device, dtype=x.dtype)
        _norm_kernel[(nprog,)](y, partial, total, BLOCK_SIZE=1024)
        _finalize_kernel[(1,)](partial, out, total, nprog, BLOCK_SIZE=1024)
        return out
