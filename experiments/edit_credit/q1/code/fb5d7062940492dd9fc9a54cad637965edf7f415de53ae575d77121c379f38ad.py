import torch
import torch.nn as nn
import triton
import triton.language as tl


# nn.SELU default parameters (same as PyTorch defaults)
ALPHA = 1.0507009873554804934193349852946
SCALE = 1.0507009873554804934193349852946
LAMBD = 1.0507009873554804934193349852946


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus: log(1 + exp(x)), stable form. beta=1, threshold=20.
    # x = where(x > 20, x, log(1 + exp(x)))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))

    # SELU: scale * lam * (where(x > 0, x, exp(x) - 1))
    # where(x>0, x, exp(x)-1) = max(x, 0) + min(x, 0) + exp(min(x, 0)) - 1
    mx = tl.maximum(sp, 0.0)
    mn = tl.minimum(sp, 0.0)
    selu_in = mx + mn + tl.exp(mn) - 1.0
    res = SCALE * selu_in

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(-1, self.input_features)
