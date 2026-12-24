import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, Out, COLS, N_PARAMS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    x = tl.load(X + row * COLS + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    val = m + tl.log(s)
    tl.store(Out + row, val)


@triton.jit
def _add_params_kernel(Out, Params, N_PARAMS, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N_PARAMS
    total = tl.sum(tl.load(Params + offs, mask=mask, other=0.0), axis=0)
    row = tl.program_id(0)
    tl.store(Out + row, tl.load(Out + row) + total)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(cols)
        _logsumexp_kernel[(rows,)](x, out, cols, len(self.paramlist), BLOCK=BLOCK)
        n_params = len(self.paramlist)
        if n_params > 0:
            params = torch.stack([p.reshape(-1) for p in self.paramlist]).contiguous()
            pblock = triton.next_power_of_2(params.numel())
            _add_params_kernel[(rows,)](out, params, params.numel(), BLOCK=pblock)
        return out
