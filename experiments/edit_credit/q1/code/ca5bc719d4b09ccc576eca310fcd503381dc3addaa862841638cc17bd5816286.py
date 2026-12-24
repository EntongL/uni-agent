import torch
import triton
import triton.language as tl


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

    # Monotonic fp32 key via integer ops on the bit pattern (sign bit inverted).
    def key(t):
        m = t.to(tl.uint32, bitcast=True)
        s = (m >> 31).to(tl.int32)
        ma = (m & 2147483647).to(tl.int32)
        return ma - s * 2147483648

    # Two 4-element maxes via bitcast tl.where + tl.maximum (avoids the
    # broken reduce/argmax path and scalar-op lowering on this backend).
    k00 = tl.maximum(tl.maximum(key(a), key(b)), tl.maximum(key(e), key(f)))
    m00 = tl.where(key(a) == k00, a,
                   tl.where(key(b) == k00, b,
                            tl.where(key(e) == k00, e, f)))

    k11 = tl.maximum(tl.maximum(key(c), key(g)), tl.maximum(key(d), key(h)))
    m11 = tl.where(key(c) == k11, c,
                   tl.where(key(g) == k11, g,
                            tl.where(key(d) == k11, d, h)))

    # avg pool 2x2 (stride 2) -> elementwise mean of the two 4-maxes.
    avg = (m00 + m11) * 0.5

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
