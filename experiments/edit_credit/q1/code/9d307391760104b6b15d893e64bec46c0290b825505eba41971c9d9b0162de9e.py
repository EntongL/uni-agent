import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Out, W: tl.constexpr, D2: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, width) pair
    b = pid // W
    w = pid % W
    # x shape: [batch, 1, height(32), width(32)]
    # dim=2 is height (size 32)
    # we need product over dim=2 of mish(x[b, 0, :, w])
    # load the 32 elements along dim=2
    offs = tl.arange(0, D2)
    ptrs = X + (b * W + w) * D2 + offs
    vals = tl.load(ptrs)
    # mish: x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(vals))
    vals_mish = vals * tl.tanh(softplus)
    result = tl.prod(vals_mish)
    # output shape: [batch, 1, width] -> [128, 32]
    out_ptr = Out + (b * W + w)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, x.shape[3], dtype=x.dtype, device=x.device)
        grid = (x.shape[0] * x.shape[3],)
        _mish_prod_kernel[grid](x, out, W=x.shape[3], D2=x.shape[2])
        return out
