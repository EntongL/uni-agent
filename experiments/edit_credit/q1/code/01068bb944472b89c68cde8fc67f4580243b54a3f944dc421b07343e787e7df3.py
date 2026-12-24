import torch
import triton
import triton.language as tl

_LIBM = torch.ops._log2_rem2_libm


@triton.jit
def _f32_l2rem2(v):
    v = tl.where(v > 0.0, v, 0.0)
    s = tl.sqrt(v)
    s = tl.where(s >= 32768.0, s / 32768.0, s)
    r = tl.sqrt(s)
    r = tl.where(r >= 128.0, r - 128.0, r)
    r = tl.where(r < 64.0, r + 64.0, r)
    r = tl.sqrt(r)
    r = tl.where(r >= 8.0, r - 8.0, r)
    r = tl.where(r < 4.0, r + 4.0, r)
    r = tl.sqrt(r)
    r = tl.where(r >= 2.0, r - 2.0, r)
    r = tl.where(r < 1.0, r + 1.0, r)
    return r


@triton.jit
def _f64_l2rem2(v):
    # opaque torch.ops custom op: f64-only 256-bit extraction x=2^k+m -> l2f2(v)
    # (exact, never overflows), then torch.remainder(log2, 2) for a bit-exact rem2.
    v2 = tl.reshape(v, (1, tl.numel(v)))
    l2v = _LIBM.log2_f64(v2)
    rem = _LIBM.remainder_f64(l2v, (2.0).to(tl.float64))
    return tl.reshape(rem, tl.shape(v))


@triton.jit
def _log2_rem2_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr, IS_F64: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    r = tl.where(IS_F64, _f64_l2rem2(v), _f32_l2rem2(v))
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        n = xf.numel()
        if n == 0:
            return torch.empty_like(xf)
        out = torch.empty_like(xf)
        bf = 1024 if xf.dtype == torch.float32 else 256
        _log2_rem2_kernel[(1,)](
            xf, out, n, BLOCK_SIZE=bf,
            IS_F64=(xf.dtype == torch.float64),
            num_warps=(16 if bf == 1024 else 8),
        )
        return out.view(x.shape)
