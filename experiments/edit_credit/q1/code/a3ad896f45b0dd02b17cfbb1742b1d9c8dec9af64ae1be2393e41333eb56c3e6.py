import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_prod_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    # softplus: log(1 + exp(x)); always positive
    sp = tl.log(1.0 + tl.exp(x))
    # product via sum of logs to avoid tl.prod
    log_sum = tl.sum(tl.log(sp), axis=0)
    prod = tl.exp(log_sum)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _softplus_prod_kernel[(x.shape[0],)](x, out, N, BLOCK=BLOCK)
        return out
