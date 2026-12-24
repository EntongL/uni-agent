import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # product == exp(sum(log(x)))
    s = tl.sum(tl.log(x), axis=0)
    prod = tl.exp(s)
    tl.store(out_ptr + pid, prod)


@triton.jit
def _argmax_kernel(p_ptr, out_ptr, n_p, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_p
    p = tl.load(p_ptr + offs, mask=mask, other=float("-inf"))
    idx = tl.argmax(p, axis=0)
    tl.store(out_ptr, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elem = x.numel()
        x = x.contiguous()
        if n_elem == 0:
            return torch.zeros((), dtype=torch.int64, device=x.device)

        BLOCK = 1024
        n_p = (n_elem + BLOCK - 1) // BLOCK
        part = torch.empty((n_p,), dtype=x.dtype, device=x.device)
        _prod_kernel[(n_p,)](x, part, n_elem, BLOCK_SIZE=BLOCK)

        out = torch.empty((), dtype=torch.int64, device=x.device)
        P_BLOCK = 1024
        n_pb = (n_p + P_BLOCK - 1) // P_BLOCK
        _argmax_kernel[(n_pb,)](part, out, n_p, BLOCK_SIZE=P_BLOCK)
        return out
