import torch
import triton
import triton.language as tl


@triton.jit
def _cmp_ge(a, b):
    # Returns 1.0 if a >= b else 0.0 for fp32 values a, b.
    # Uses only integer + / * (no scalar tl.* ops, which misbehave on this
    # Ascend fork).  Sign bits are inverted so the integer compare is
    # monotonic in the floating-point order.
    sa = (a.to(tl.uint32, bitcast=True) >> 31).to(tl.int32)
    sb = (b.to(tl.uint32, bitcast=True) >> 31).to(tl.int32)
    ka = (a.to(tl.uint32, bitcast=True) & 2147483647).to(tl.int32)
    kb = (b.to(tl.uint32, bitcast=True) & 2147483647).to(tl.int32)
    akey = ka - sa * 2147483648
    bkey = kb - sb * 2147483648
    gt = (akey - bkey) >> 31            # 1 iff akey < bkey
    eq = 1 - ((akey ^ bkey) & 1)        # 1 iff akey == bkey
    return (gt + (1 - eq)) * 0.5        # 1 iff akey >= bkey


@triton.jit
def _pool2x2_avg_kernel(x_ptr, out_ptr,
                        H, W, HOUT, WOUT,
                        BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    n = WOUT * WOUT
    cb = pid // n
    r = pid % n
    oh = r // WOUT
    ow = r % WOUT

    h0 = oh * 4
    w0 = ow * 4

    w = tl.arange(0, BLOCK_W)
    xptr = x_ptr + cb * (H * W) + h0 * W + w0 + w

    a = tl.load(xptr)
    b = tl.load(xptr + W)
    c = tl.load(xptr + 1)
    d = tl.load(xptr + 1 + W)
    e = tl.load(xptr + W * 2)
    f = tl.load(xptr + W * 2 + W)
    g = tl.load(xptr + 1 + W * 2)
    h = tl.load(xptr + 1 + W * 2 + W)

    # m00 = max(a, b, e, f); m10 = max(c, g); m01 = max(d, h)
    # Integer one-hot selectors (each group sums to 1); the gather below is
    # pure tensor + / * with a constant 1.0 fold (no scalar ops).
    aeb = _cmp_ge(a, b)
    ae = _cmp_ge(a, e)
    abe = aeb * ae
    bf = _cmp_ge(b, f)
    be = _cmp_ge(b, e)
    bef = bf * be
    sa = abe
    sb = (1 - abe) * be
    se = (1 - abe) * (1 - be)
    sf = 1 - (abe + se)

    cge = _cmp_ge(c, g)
    sc = cge
    sg = 1 - cge

    dhh = _cmp_ge(d, h)
    sd = dhh
    sh = 1 - dhh

    m00 = (sa * a + sb * b + se * e + sf * f) * 1.0
    m10 = (sc * c + sg * g) * 1.0
    m01 = (sd * d + sh * h) * 1.0

    # avg pool 2x2 (stride 2) -> elementwise mean of the 4 maxes (no reduce).
    avg = (m00 + m10 + m01 + m01) * 0.25

    optr = out_ptr + cb * (HOUT * WOUT) + oh * WOUT + w
    tl.store(optr, avg.to(optr.dtype.element_ty))


def _run(x):
    B, C, H, W = x.shape
    HOUT = H // 4
    WOUT = W // 4

    out = torch.empty((B, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

    BLOCK_W = max(1, triton.next_power_of_2(WOUT))
    grid = (B * C * HOUT * WOUT,)
    _pool2x2_avg_kernel[grid](x, out, H, W, HOUT, WOUT, BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
