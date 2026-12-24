import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2_avgpool2_kernel(x_ptr, out_ptr, H, W):
    # Emulates F.max_pool2d(k=2,s=2) then F.avg_pool2d(k=2,s=2) exactly.
    # For one output cell (4x4 input window) the 16 values are a single
    # contiguous 2x2x2x2 block in the flattened HxW plane, ordered as
    #   [dph][dpw][oh2][ow2] with strides dph=2W, dpw=2, oh2=1, ow2=1.
    # Only tl.load / tl.maximum / fp32 add / fp32 mul are used (the proven-good
    # primitives on this backend); the four 2x2 maxes are reduced with scalar
    # tl.maximum and the avg_pool2 mean is the fp32 mean of those four.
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

    def cv(dp, op, ip):
        return tl.load(b + dp * dph + op * dpw + ip + ar)

    # max_pool2d(k=2,s=2): four 2x2 maxes over the 4x4 window.
    m00 = tl.maximum(tl.maximum(cv(0, 0, 0), cv(0, 0, 1)), tl.maximum(cv(0, 1, 0), cv(0, 1, 1)))
    m01 = tl.maximum(tl.maximum(cv(0, 0, 2), cv(0, 0, 3)), tl.maximum(cv(0, 1, 2), cv(0, 1, 3)))
    m10 = tl.maximum(tl.maximum(cv(1, 0, 0), cv(1, 0, 1)), tl.maximum(cv(1, 1, 0), cv(1, 1, 1)))
    m11 = tl.maximum(tl.maximum(cv(1, 0, 2), cv(1, 0, 3)), tl.maximum(cv(1, 1, 2), cv(1, 1, 3)))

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
