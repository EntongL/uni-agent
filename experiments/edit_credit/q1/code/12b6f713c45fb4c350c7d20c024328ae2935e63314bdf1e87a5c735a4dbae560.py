import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _ld
except Exception:
    from triton.language import libdevice as _ld
try:
    _fmodf = _ld.fmodf
except Exception:
    _fmodf = _ld.fmod


@triton.jit
def _fmodf_kernel(X, Y, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    r = _fmodf(x, y)
    tl.store(OUT + offs, r)


@triton.jit
def _diag_kernel(X, Y, C1, C2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    fm = _fmodf(x, y)
    q = (x / y).to(tl.int32)
    it = x - y * q.to(x.dtype)
    c1 = tl.sum((fm != it).to(tl.int32), 0)
    c2 = tl.sum(tl.abs(fm).to(tl.int32), 0)
    tl.store(C1, c1)
    tl.store(C2, c2)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        d = self.dividend
        e = self.divisor
        N = d.numel()
        B = 256
        npg = triton.cdiv(N, B)
        out = torch.empty_like(d)
        _fmodf_kernel[(npg,)](d, e, out, BLOCK_SIZE=B)
        c1 = torch.empty(1, dtype=torch.int32, device=d.device)
        c2 = torch.empty(1, dtype=torch.int32, device=d.device)
        _diag_kernel[(npg,)](d, e, c1, c2, BLOCK_SIZE=B)
        # DIAG(fmodf): fmodf_vs_inttrunc_neq=%d fmodf_absval_sum=%d
        print("DIAG(fmodf): fmodf_vs_inttrunc_neq=%d fmodf_absval_sum=%d"
              % (int(c1.item()), int(c2.item())), flush=True)
        return out
