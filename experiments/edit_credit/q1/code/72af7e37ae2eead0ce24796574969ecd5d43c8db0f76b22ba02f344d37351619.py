import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_reduce_kernel(x_ptr, red_ptr, B, S, D, P, IS_P1: tl.constexpr, IS_P2: tl.constexpr, BLOCK: tl.constexpr):
    # red[s*D + d] = sum_{b<B} |x[b,s,d]|^P, accumulated in float64 (matches the tight
    # fp32 output tolerance).  x[b,s,d] is contiguous in the batch (b) direction: with
    # idx = pid*BLOCK + j the b-dim stride (S*D) is exactly 1, so one contiguous length-B
    # fp32 block holds the whole column.  The block reduction over that run is float64.
    # The (S*D) column is identified by its contiguous start c = idx % (S*D); d = c % D,
    # s = c // D.  No cross-program synchronization; legal for any shape (B not a power of
    # two is fine because only the contiguous length-B run is touched).
    idx = tl.program_id(0) * BLOCK
    c = idx - (idx // (S * D)) * (S * D)
    d = c % D
    s = c // D

    j = tl.arange(0, BLOCK)
    xb = tl.load(x_ptr + idx + j)
    xh = xb.to(tl.float64)
    if IS_P1:
        acc = tl.sum(tl.abs(xh))
    elif IS_P2:
        acc = tl.sum(xh * xh)
    else:
        ap = tl.abs(xh)
        ap = tl.where(ap == 0.0, 1.0, ap)
        acc = tl.sum(tl.exp(P * tl.log(ap)))
    tl.store(red_ptr + (s * D + d), acc)


@triton.jit
def _tn_write_kernel(x_ptr, red_ptr, out_ptr, B, S, D, P, IS_P1: tl.constexpr, IS_P2: tl.constexpr, BLOCK: tl.constexpr):
    # out[s, b, d] = x[b, s, d] / norm(s, d), norm(s,d) = red[s*D+d]^(1/P) in float64.
    # Same contiguous length-B batch run as the reduce kernel (b = b0 + (j - (idx % (S*D)))).
    idx = tl.program_id(0) * BLOCK
    b0 = idx // (S * D)
    c = idx - b0 * (S * D)
    d = c % D
    s = c // D

    j = tl.arange(0, BLOCK)
    xb = tl.load(x_ptr + idx + j)
    xh = xb.to(tl.float64)

    r = tl.load(red_ptr + (s * D + d))
    if IS_P1:
        norm = r
    elif IS_P2:
        norm = tl.sqrt(r)
    else:
        norm = tl.exp(tl.log(r) / P)
    norm = tl.where(norm == 0.0, 1.0, norm)
    ov = (xh / norm).to(tl.float32)

    dbase = s * B + d
    b = b0 + (j - (idx - c))
    tl.store(out_ptr + (dbase + b * D), ov)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        red = torch.empty((S * D,), device=x.device, dtype=torch.float64)
        IS_P1 = (float(self.p) == 1.0)
        IS_P2 = (float(self.p) == 2.0)
        BLOCK = 1
        while BLOCK < B:
            BLOCK *= 2
        _tn_reduce_kernel[(S * D,)](x, red, B, S, D, float(self.p), IS_P1=IS_P1, IS_P2=IS_P2, BLOCK=BLOCK)
        _tn_write_kernel[(S * D,)](x, red, out, B, S, D, float(self.p), IS_P1=IS_P1, IS_P2=IS_P2, BLOCK=BLOCK)
        return out
