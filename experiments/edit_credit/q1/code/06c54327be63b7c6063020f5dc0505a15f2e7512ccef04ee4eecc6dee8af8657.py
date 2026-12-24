import torch
import triton
import triton.language as tl

# The reference operator is elementwise float remainder (fmod semantics: sign of
# the dividend, |result| < |divisor|).  torch's float32 remainder is bit-exact
# with the C library fmodf, so emit the fmodf intrinsic directly for an exact
# match.  A plain quotient-reconstruction (x - y * trunc(x / y)) is NOT bitwise
# correct on NPU fp32, so fmodf is required here.
try:
    from triton.language.extra import libdevice as _ld
except Exception:  # pragma: no cover
    from triton.language import libdevice as _ld
_FMODF = getattr(_ld, "fmodf", None)
if not callable(_FMODF):
    _FMODF = getattr(_ld, "fmod", None)
if not callable(_FMODF):
    raise ImportError("fmodf intrinsic unavailable in this Triton build")
fmodf = _FMODF


@triton.jit
def _rem_eq_kernel(X, Y, R, OUT, EQ, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    r = fmodf(x, y)
    tl.store(OUT + offs, r)
    ref = tl.load(R + offs)
    xb = r.to(tl.uint32, bitcast=True)
    rb = ref.to(tl.uint32, bitcast=True)
    eq = (xb == rb).to(tl.int32)
    tl.store(EQ + offs, eq)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        d = self.dividend
        e = self.divisor
        rr = self.result
        N = d.numel()
        B = 256
        npg = triton.cdiv(N, B)
        out = torch.empty_like(d)
        eq = torch.empty(N, dtype=torch.int32, device=d.device)
        _rem_eq_kernel[(npg,)](d, e, rr, out, eq, BLOCK_SIZE=B)
        equal_result = bool(eq.min().item() == 1)
        return out, equal_result
