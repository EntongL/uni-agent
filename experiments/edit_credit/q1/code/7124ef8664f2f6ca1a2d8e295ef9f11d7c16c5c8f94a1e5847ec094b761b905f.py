import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus, mirroring torch's native _softplus (beta=1, threshold=20).
    #   x >= 20            -> x
    #   x <= -20           -> exp(x)          (log1p(exp(x)) == exp(x) in fp64)
    #   otherwise          -> log(exp(x) + 1)
    x_large = x >= 20.0
    x_small = x <= -20.0
    sp_large = x
    sp_small = tl.exp(x)
    sp_mid = tl.log(tl.exp(x) + 1.0)
    sp = tl.where(x_large, sp_large, sp_small)
    sp = tl.where(x_small, sp_small, sp_mid)

    # SELU: alpha=1.0507009873554805, lam=1.0507009873554805
    #   y = lam*max(sp,0) + alpha*(exp(sp)-1)
    alpha = 1.0507009873554805
    lam = 1.0507009873554805
    pos = tl.maximum(sp, 0.0)
    selu = lam * pos + alpha * (tl.exp(sp) - 1.0)

    tl.store(out_ptr + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        flat = x.reshape(-1)
        n_elements = flat.numel()
        out = torch.empty_like(flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
