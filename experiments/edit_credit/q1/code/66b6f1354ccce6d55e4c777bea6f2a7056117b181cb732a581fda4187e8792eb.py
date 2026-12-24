import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_sum_kernel(x_ptr, bias_ptr, out_ptr, N, num_params,
                          BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    lse = m + tl.log(s)
    poffs = tl.arange(0, BLOCK_P)
    pmask = poffs < num_params
    bias = tl.load(bias_ptr + poffs, mask=pmask, other=0.0)
    bsum = tl.sum(bias, axis=0)
    tl.store(out_ptr + row, lse + bsum)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        bias = torch.cat([p.reshape(-1) for p in self.paramlist])
        num_params = bias.numel()
        out = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(cols)
        BLOCK_P = triton.next_power_of_2(num_params)
        _logsumexp_sum_kernel[(rows,)](
            x, bias, out, cols, num_params,
            BLOCK_N=BLOCK_N, BLOCK_P=BLOCK_P,
        )
        return out
