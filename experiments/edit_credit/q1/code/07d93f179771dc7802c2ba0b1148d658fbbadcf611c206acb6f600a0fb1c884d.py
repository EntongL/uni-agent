import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2_avgpool2_kernel(x_ptr, out_ptr, H, W):
    # Emulates F.max_pool2d(k=2,s=2) then F.avg_pool2d(k=2,s=2) exactly.
    # For output cell (oh, ow) the 4x4 input window starts at (oh*4, ow*4).
    # The four 2x2 maxes each use 4 values at offsets
    #   (2*ih + ih2)*W + (2*iw + iw2)  (ih,iw in {0,1}; ih2,iw2 in {0,1})
    # which is the standard max_pool2d(k=2,s=2) window addressing.  The
    # four 2x2 maxes are reduced with scalar tl.maximum; the avg_pool2 mean
    # is the fp32 mean of those four.  Only tl.load / tl.maximum / fp32 add /
    # fp32 mul are used (no nested defs, no tl.stack, no axis reduce, no
    # bitcast, no 16-element contiguous tile).
    pid = tl.program_id(0)
    WOUT = W // 4
    HOUT = H // 4
    ow = pid % WOUT
    oh = (pid // WOUT) % HOUT
    cb = pid // (HOUT * WOUT)

    base = cb * (H * W) + (oh * 4) * W + (ow * 4)
    b = x_ptr + base
    ar = tl.arange(0, 1)

    # max_pool2d(k=2,s=2): four 2x2 maxes over the 4x4 window.
    m00 = tl.maximum(tl.maximum(tl.load(b + 0 * W + 0 + ar),
                                tl.load(b + 0 * W + 1 + ar)),
                     tl.maximum(tl.load(b + 1 * W + 0 + ar),
                                tl.load(b + 1 * W + 1 + ar)))
    m01 = tl.maximum(tl.maximum(tl.load(b + 0 * W + 2 + ar),
                                tl.load(b + 0 * W + 3 + ar)),
                     tl.maximum(tl.load(b + 1 * W + 2 + ar),
                                tl.load(b + 1 * W + 3 + ar)))
    m10 = tl.maximum(tl.maximum(tl.load(b + 2 * W + 0 + ar),
                                tl.load(b + 2 * W + 1 + ar)),
                     tl.maximum(tl.load(b + 3 * W + 0 + ar),
                                tl.load(b + 3 * W + 1 + ar)))
    m11 = tl.maximum(tl.maximum(tl.load(b + 2 * W + 2 + ar),
                                tl.load(b + 2 * W + 3 + ar)),
                     tl.maximum(tl.load(b + 3 * W + 2 + ar),
                                tl.load(b + 3 * W + 3 + ar)))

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
