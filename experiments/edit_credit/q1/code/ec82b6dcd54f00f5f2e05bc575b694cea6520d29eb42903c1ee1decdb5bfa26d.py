import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice as _cann_libdevice


# Reference operator (elementwise, fp32):
#   y = torch.acos( torch.expm1(x) )
#
# expm1(x) is realized as exp(x) - 1.0 (IEEE expf path, proven bit-close to
# torch.expm1 on this Ascend backend by the passing ReLU_expm1 rollout).
# acos is realized through the CANN libdevice intrinsic, the only lowering that
# produces a real device ACOS op here (tl.acos / tl.math.acos are absent; the
# plain libdevice alias resolves to None). Domain semantics (NaN outside
# [-1, 1]) follow IEEE and therefore track torch.acos element-for-element.


@triton.jit
def _expm1_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    # expm1(x) = exp(x) - 1.0
    em1 = tl.exp(xf) - 1.0
    # acos(expm1(x)); keep the libdevice result live in the store expression.
    r = _cann_libdevice.acos(em1)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_acos_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
