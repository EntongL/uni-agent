import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(X, BIAS, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus with beta=1, threshold=20: log1p(exp(x)) for x < 20 else x
    exp_x = tl.exp(x)
    sp = tl.where(x < 20.0, tl.log(1.0 + exp_x), x)
    bias_val = tl.load(BIAS)
    eq = (sp == bias_val)
    tl.store(OUT + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        inp = x.contiguous()
        N = inp.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_eq_kernel[grid](inp, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
