import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2_avgpool2_kernel(x_ptr, out_ptr, H, W):
    pid = tl.program_id(0)
    WOUT = W // 4
    HOUT = H // 4
    ow = pid % WOUT
    oh = (pid // WOUT) % HOUT
    cb = pid // (HOUT * WOUT)

    # The 16 inputs of one (max_pool2 -> avg_pool2) output cell form a single
    # contiguous 2x2x2x2 block in the flattened HxW plane, ordered as
    #   [dph][dpw][oh2][ow2]  with strides dph=2W, dpw=2, oh2=1, ow2=1.
    # avg_pool2(k=2,s=2) of the four 2x2 maxes over a 4x4 window equals the
    # max of the 4 corner 2x2-maxes, which is max - min over the 16-value tile.
    dph = 2 * W
    dpw = 2
    r = tl.arange(0, 16)
    off = ((r // 4) * dph + (r % 4) * dpw) * 4 + (r // 2) % 2 * 2 + (r % 2)
    base = cb * (H * W) + (oh * 4) * W + ow * 4
    vals = tl.load(x_ptr + base + off)
    m = tl.max(vals, 0)
    n = tl.min(vals, 0)
    tl.store(out_ptr + pid, (m - n) * 0.25)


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
