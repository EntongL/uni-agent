import torch
import triton
import triton.language as tl


@triton.jit
def _sum_sq_diff_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = x - y
    sq = d * d
    partial = tl.sum(sq, axis=0)
    tl.store(out_ptr + pid, partial)


@triton.jit
def _sinc_kernel(partial_ptr, out_ptr, nparts, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < nparts
    part = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(part, axis=0)
    distance = tl.sqrt(total)
    pi = 3.141592653589793
    pi_d = pi * distance
    sin_v = tl.sin(pi_d)
    out = tl.where(distance == 0.0, 1.0, sin_v / pi_d)
    tl.store(out_ptr, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        x_flat = x.contiguous().view(-1)
        y_flat = y.contiguous().view(-1)
        n = x_flat.numel()

        BLOCK_SIZE = 1024
        nparts = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        partial = torch.empty(nparts, device=device, dtype=torch.float32)
        _sum_sq_diff_kernel[(nparts,)](x_flat, y_flat, partial, n, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((), device=device, dtype=torch.float32)
        PB = triton.next_power_of_2(nparts)
        _sinc_kernel[(1,)](partial, out, nparts, BLOCK_SIZE=PB)
        return out
