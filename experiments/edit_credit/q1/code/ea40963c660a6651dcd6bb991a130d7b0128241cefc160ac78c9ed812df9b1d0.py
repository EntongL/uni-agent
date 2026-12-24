import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2_avgpool2_kernel(x_ptr, out_ptr, H, W):
    # Emulates F.max_pool2d(k=2,s=2) then F.avg_pool2d(k=2,s=2) exactly.
    # For one output cell (4x4 input window) the 16 values are a single
    # contiguous 2x2x2x2 block in the flattened HxW plane, ordered as
    #   [dph][dpw][oh2][ow2] with strides dph=2W, dpw=2, oh2=1, ow2=1.
    # max_pool2 -> 2x2 maxes; avg_pool2 -> mean of the 4 corner maxes.
    # (The max-of-4-corner-maxes identity is NOT max-min, so we compute the
    #  four corner maxes literally with tl.max, then average with tl.sum.)
    pid = tl.program_id(0)
    WOUT = W // 4
    HOUT = H // 4
    ow = pid % WOUT
    oh = (pid // WOUT) % HOUT
    cb = pid // (HOUT * WOUT)

    dph = 2 * W
    dpw = 2
    base = cb * (H * W) + (oh * 4) * W + ow * 4

    def cval(dp, op, ip):
        return tl.load(x_ptr + base + dp * dph + op * dpw + ip)

    # max_pool2d(k=2,s=2): four 2x2 maxes over the 4x4 window.
    m00 = tl.max(tl.max(cval(0, 0, 0), cval(0, 0, 1)), tl.max(cval(0, 1, 0), cval(0, 1, 1)))
    m01 = tl.max(tl.max(cval(0, 0, 2), cval(0, 0, 3)), tl.max(cval(0, 1, 2), cval(0, 1, 3)))
    m10 = tl.max(tl.max(cval(1, 0, 0), cval(1, 0, 1)), tl.max(cval(1, 1, 0), cval(1, 1, 1)))
    m11 = tl.max(tl.max(cval(1, 0, 2), cval(1, 0, 3)), tl.max(cval(1, 1, 2), cval(1, 1, 3)))

    # avg_pool2d(k=2,s=2): mean of the four maxes.
    avg = tl.sum(tl.stack((m00, m01, m10, m11), 0)) * 0.25

    tl.store(out_ptr + pid, avg)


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
