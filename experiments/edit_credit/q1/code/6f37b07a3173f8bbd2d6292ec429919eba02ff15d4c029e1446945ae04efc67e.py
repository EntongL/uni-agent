import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, Partial, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('inf'))
    m = tl.min(vals)
    tl.store(Partial + pid, m)


@triton.jit
def _scalar_kernel(Partial, PartialOut, Out, nP, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < nP
    vals = tl.load(Partial + offs, mask=mask, other=float('inf'))
    mn = tl.min(vals)
    rad = mn * (3.14159265358979323846 / 180.0)
    newv = rad / reduction_ratio
    if tl.program_id(0) == 0:
        tl.store(PartialOut, mn)
        tl.store(Out, newv)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        BLOCK_SIZE = 1024
        nP = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        Partial = torch.empty(nP, dtype=x.dtype, device=x.device)
        _min_kernel[(nP,)](x, Partial, N, BLOCK_SIZE=BLOCK_SIZE)
        PartialOut = torch.empty((), dtype=x.dtype, device=x.device)
        Out = torch.empty((), dtype=x.dtype, device=x.device)
        SB = triton.next_power_of_2(max(nP, 1))
        _scalar_kernel[(1,)](Partial, PartialOut, Out, nP, self.reduction_ratio, BLOCK_SIZE=SB)
        return Out
