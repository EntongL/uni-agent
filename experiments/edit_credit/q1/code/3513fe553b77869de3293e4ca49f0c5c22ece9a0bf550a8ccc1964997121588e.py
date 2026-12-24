import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_add_kernel(X, INP, BIAS, OUT,
                    total, inp_last_prod,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    xv = tl.load(X + offs, mask=mask)
    # input_tensor has shape trailing dims of x; it repeats per batch row.
    # linear index into the trailing block == offs % inp_last_prod
    inp_idx = offs % inp_last_prod
    iv = tl.load(INP + inp_idx, mask=mask)
    bv = tl.load(BIAS)  # bias shape (1,) -> scalar broadcast
    res = tl.minimum(xv, iv) + bv
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_tensor = nn.Parameter(torch.randn(input_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        xc = x.contiguous()
        total = x.numel()
        inp_last_prod = self.input_tensor.numel()
        out = torch.empty_like(xc)
        BLOCK_SIZE = 512
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _min_add_kernel[grid](xc, self.input_tensor, self.bias, out,
                              total, inp_last_prod, BLOCK_SIZE=BLOCK_SIZE)
        return out
