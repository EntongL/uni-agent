import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, Params, Out, N, NumParams, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)
    # load and sum params
    psum = tl.zeros([1], dtype=tl.float32)
    for i in range(NumParams):
        psum += tl.load(Params + i)
    tl.store(Out + row, result + tl.sum(psum))


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(n_cols)
        # Stack params into a single contiguous tensor for the kernel
        params = torch.stack([p for p in self.paramlist]).to(x.device)
        num_params = params.shape[0]
        _logsumexp_kernel[(n_rows,)](x, params, out, n_cols, num_params, BLOCK_N=BLOCK_N)
        return out
