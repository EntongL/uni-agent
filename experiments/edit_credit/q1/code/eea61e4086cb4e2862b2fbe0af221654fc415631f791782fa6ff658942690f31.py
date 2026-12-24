import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_reduce_kernel(X, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    # Grid-stride product reduction over all n_elem elements.
    # Product is computed as exp(sum(log(x))) so no tl.prod is required.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask, other=1.0)
    lx = tl.log(x, 0)
    local = tl.exp(tl.sum(lx, axis=0))

    if num_progs > 1:
        # Cross-program combine via atomic addition into a 0.0 seed.
        tl.atomic_add(Out, local)
    else:
        tl.store(Out, local)


@triton.jit
def _argmax_scalar_kernel(S, OutIdx):
    # torch.argmax on a 0-dim scalar tensor: a single-element tensor's argmax
    # is always index 0 (int64).
    s = tl.load(S)
    idx = tl.where(s == s, 0, 0)  # scalar is always present -> index 0
    tl.store(OutIdx, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        out.fill_(0.0)  # seed for cross-program atomic addition

        BLOCK_SIZE = 1024
        if n_elem > 0:
            grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
            _prod_reduce_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)

        idx = torch.empty((), dtype=torch.int64, device=x.device)
        _argmax_scalar_kernel[(1,)](out, idx)
        return idx
