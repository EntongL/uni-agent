import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# libdevice.acos is a @wraps python shim whose signature omits the _builder
# kwarg the JIT injects. Grab the underlying @triton.jit function directly.
_acos = getattr(libdevice.acos, "__wrapped__", None)
if _acos is None:
    _acos = libdevice.acos


@triton.jit
def _acos_maximum_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(_acos(x), 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_maximum_kernel[grid](x, out, n, BLOCK=block)
        return out
