import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_op_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # y = x * softplus(x) = x * log1p(exp(x))   (MishOp)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x.to(tl.float32)
    sp = tl.log(1.0 + tl.exp(x))
    y = x * sp
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _div_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # y = hardsigmoid(x / 2.0) = clamp(0.2 * (x/2.0) + 0.5, 0, 1)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x.to(tl.float32)
    h = x * 0.5
    out = 0.2 * h + 0.5
    out = tl.maximum(tl.minimum(out, 1.0), 0.0)
    tl.store(Y + offs, out, mask=mask)


def _apply_per_element(x):
    """Run MishOp(x)/2.0 -> hardsigmoid over every element of x via Triton."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    x_flat = x.reshape(-1)
    N = x_flat.numel()
    if N == 0:
        return x.clone()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    y = torch.empty_like(x_flat)
    _mish_op_kernel[grid](x_flat, y, N, BLOCK_SIZE=BLOCK_SIZE)

    y2 = torch.empty_like(y)
    _div_hardsigmoid_kernel[grid](y, y2, N, BLOCK_SIZE=BLOCK_SIZE)

    return y2.reshape(orig_shape).to(orig_dtype)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # Mirror the reference ModuleList of one MishOp, so the forward
        # return structure (a length-1 list of per-element tensors) matches.
        self.mish = nn.Mish()

    def forward(self, x):
        # Reference: x = self.mish(x)  ->  ModuleList of [MishOp()] -> [MishOp(x)]
        # then / 2.0 and hardsigmoid are elementwise over that 1-element list.
        return [_apply_per_element(t) for t in self.mish(x)]
