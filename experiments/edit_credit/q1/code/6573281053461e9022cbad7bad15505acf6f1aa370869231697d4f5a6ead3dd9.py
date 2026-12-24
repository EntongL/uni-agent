import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2_avgpool2_kernel(x_ptr, out_ptr, H, W):
    # Emulates F.max_pool2d(k=2,s=2) then F.avg_pool2d(k=2,s=2) exactly.
    # One output cell reads a contiguous 2x2x2x2 block of 16 values in the
    # flattened HxW plane (strides dph=2W, dpw=2, oh2=1, ow2=1).  The four
    # 2x2 maxes are reduced with scalar tl.maximum; the avg_pool2 mean is the
    # fp32 mean of those four.  Only tl.load / tl.maximum / fp32 add / fp32
    # mul are used (no nested defs, no tl.stack, no axis reduce, no bitcast).
    pid = tl.program_id(0)
    WOUT = W // 4
    HOUT = H // 4
    ow = pid % WOUT
    oh = (pid // WOUT) % HOUT
    cb = pid // (HOUT * WOUT)

    dph = 2 * W
    dpw = 2
    base = cb * (H * W) + (oh * 4) * W + ow * 4
    b = x_ptr + base
    ar = tl.arange(0, 1)

    # max_pool2d(k=2,s=2): four 2x2 maxes over the 4x4 window.
    m00 = tl.maximum(tl.maximum(tl.load(b + 0 * dph + 0 * dpw + 0 + ar),
                                tl.load(b + 0 * dph + 0 * dpw + 1 + ar)),
                     tl.maximum(tl.load(b + 0 * dph + 1 * dpw + 0 + ar),
                                tl.load(b + 0 * dph + 1 * dpw + 1 + ar)))
    m01 = tl.maximum(tl.maximum(tl.load(b + 0 * dph + 0 * dpw + 2 + ar),
                                tl.load(b + 0 * dph + 0 * dpw + 3 + ar)),
                     tl.maximum(tl.load(b + 0 * dph + 1 * dpw + 2 + ar),
                                tl.load(b + 0 * dph + 1 * dpw + 3 + ar)))
    m10 = tl.maximum(tl.maximum(tl.load(b + 1 * dph + 0 * dpw + 0 + ar),
                                tl.load(b + 1 * dph + 0 * dpw + 1 + ar)),
                     tl.maximum(tl.load(b + 1 * dph + 1 * dpw + 0 + ar),
                                tl.load(b + 1 * dph + 1 * dpw + 1 + ar)))
    m11 = tl.maximum(tl.maximum(tl.load(b + 1 * dph + 0 * dpw + 2 + ar),
                                tl.load(b + 1 * dph + 0 * dpw + 3 + ar)),
                     tl.maximum(tl.load(b + 1 * dph + 1 * dpw + 2 + ar),
                                tl.load(b + 1 * dph + 1 * dpw + 3 + ar)))

    # avg_pool2d(k=2,s=2): fp32 mean of the four maxes.
    avg = ((m00 + m01) + (m10 + m11)) * 0.25

    tl.store(out_ptr + pid + ar, avg)


def _run(x):
    B, C, H, W = x.shape
    HOUT = H // 4
    WOUT = W // 4
    out = torch.empty((B, C, HOUT, WOUT), device=x.device, dtype=x.dtype)
    grid = (B * C * HOUT * WOUT,)
    _maxpool2_avgpool2_kernel[grid](x, out, H, W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
