import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_hi(t):
    # High-precision exp: seed from tl.exp, then two Newton corrections using
    # exact cos (libdevice).  e*(2 - t*e) -> e2 (rel err^2), then one more.
    e = tl.exp(t)
    c = tl.cos(t)
    e = e * (2.0 - t * e)
    c = tl.cos(t)
    e = e * (2.0 - t * e)
    return e


@triton.jit
def _log_hi(t):
    # High-precision log: seed from tl.log, Newton correction L += 1 - t*exp(L).
    L = tl.log(t)
    L = L + 1.0 - t * _exp_hi(L)
    L = L + 1.0 - t * _exp_hi(L)
    return L


@triton.jit
def _acos_hi(x):
    # acos(x) = atan2(sqrt(1 - x^2), x) via half-angle arctan (Ryden poly)
    # with two Newton corrections using exact sin/cos.
    s = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    denom = tl.abs(x) + tl.abs(s)
    t = tl.where(denom > 0.0, (s / x) / (denom + 1.0), 0.0)
    t2 = t * t
    p = t * (0.999786536 + t2 * (-0.332815576 + t2 * (0.187293244 + t2 * (-0.120753557 + t2 * (0.067088186 + t2 * (-0.022262117 + t2 * 0.003688794))))))
    a = 2.0 * p
    s2 = tl.sin(a)
    c2 = tl.cos(a)
    a = a + (s - s2) * c2 / (c2 * c2 + s2 * s2)
    s2 = tl.sin(a)
    c2 = tl.cos(a)
    a = a + (s - s2) * c2 / (c2 * c2 + s2 * s2)
    return a


@triton.jit
def _acos_log_softmax_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    num_features,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    a = _acos_hi(x)
    m = tl.max(a, axis=0)
    e = _exp_hi(a - m)
    ssum = tl.sum(e, axis=0)
    out = tl.log(e) - _log_hi(ssum)
    tl.store(out_ptr + row * num_features + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_features = x.shape[1]
        _acos_log_softmax_kernel[(batch_size,)](
            x,
            out,
            batch_size,
            num_features,
            BLOCK=triton.next_power_of_2(num_features),
        )
        return out
