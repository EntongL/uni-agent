import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, N, mean_ptr, ss_ptr, BLOCK: tl.constexpr):
    # per-program partial sums of x and x*x
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(mean_ptr + pid, tl.sum(x, axis=0))
    tl.store(ss_ptr + pid, tl.sum(x * x, axis=0))


@triton.jit
def _finish_kernel(mean_ptr, ss_ptr, NUM_PROGS, total_n, std_ptr, bool_ptr, BLOCK: tl.constexpr):
    # reduce the partial sums across programs and compute population std
    offs = tl.arange(0, BLOCK)
    mask = offs < NUM_PROGS
    sm = tl.sum(tl.load(mean_ptr + offs, mask=mask, other=0.0), axis=0)
    ss = tl.sum(tl.load(ss_ptr + offs, mask=mask, other=0.0), axis=0)
    mean = sm / total_n
    var = ss / total_n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    tl.store(std_ptr, std)
    # torch.all(std) over a 0-dim tensor -> bool(std)
    tl.store(bool_ptr, std != 0.0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        block = 1024
        npg = triton.cdiv(n, block)
        dev = x.device
        mean_p = torch.empty(npg, dtype=x.dtype, device=dev)
        ss_p = torch.empty(npg, dtype=x.dtype, device=dev)
        std_buf = torch.empty(1, dtype=x.dtype, device=dev)
        bool_buf = torch.empty(1, dtype=torch.bool, device=dev)
        # fixed power-of-two grid for the reduction; finish block >= npg
        grid = 1
        while grid < npg:
            grid = grid * 2
        _std_kernel[(grid,)](x, n, mean_p, ss_p, BLOCK=block)
        _finish_kernel[(1,)](mean_p, ss_p, npg, n, std_buf, bool_buf, BLOCK=grid)
        # torch.all(scalar) is a 0-dim bool tensor
        return bool_buf.reshape(())


def get_inputs():
    batch_size = 16
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return []
