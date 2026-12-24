import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

    # Softplus(beta=1, threshold=20): log(1+e^x), x if x>20. Safe for x<0.
    sp = tl.where(x > 20.0, x, tl.where(x > 0.0, x + tl.log1p(tl.exp(-x)), tl.log1p(tl.exp(x))))

    # SELU: scale * (alpha*exp(x)-alpha) if x<0 else scale*x
    sp = sp.to(tl.float32)
    sp = tl.maximum(sp, 0.0)  # sp >= 0 in float range
    selu = tl.where(sp > 0.0, 1.0507009873554805 * sp,
                    1.0507009873554805 * (1.050700987355480493 * tl.exp(sp) - 1.050700987355480493))

    tl.store(out_ptr + offs, selu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        orig_shape = x.shape
        x = x.view(-1, self.input_features)
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
