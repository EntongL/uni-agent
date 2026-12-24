import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool_avgpool_kernel(X, Y,
                            C, H, W,
                            HOUT, WOUT,
                            TOTAL,
                            BLOCK_16: tl.constexpr):
    # One program per output element (n, c, oh, ow).
    # Reference: avg_pool2d(max_pool2d(x, 2, 2), 2, 2)
    pid = tl.program_id(0)
    if pid >= TOTAL:
        return

    ow = pid % WOUT
    t = pid // WOUT
    oh = t % HOUT
    t = t // HOUT
    c = t % C
    n = t // C

    r0 = oh * 4
    w0 = ow * 4
    base = X + n * C * H * W + c * H * W + r0 * W + w0

    # 16 linear offsets of the 4x4 window: rr*W + cc, rr,cc in [0,4).
    k = tl.arange(0, 16)
    rr = k // 4
    cc = k % 4
    win_off = rr * W + cc
    v = tl.load(base + win_off)            # [16]

    # reshape [16] -> [2,2,2,2]  (row-major: [bi,ri,bj,cj])
    m = tl.reshape(v, (2, 2, 2, 2))
    a4 = tl.max(m, axis=3)                 # max over cj -> [2,2,2] (bi,ri,bj)
    a2 = tl.max(a4, axis=1)                # max over ri -> [2,2] (bi,bj)
    avg = tl.sum(tl.sum(a2, axis=1), axis=0) / 4.0

    yoff = n * C * HOUT * WOUT + c * HOUT * WOUT + oh * WOUT + ow
    tl.store(Y + yoff, avg)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HOUT = H // 4
        WOUT = W // 4
        out = torch.empty((N, C, HOUT, WOUT), dtype=x.dtype, device=x.device)
        TOTAL = N * C * HOUT * WOUT

        grid = (TOTAL,)
        _maxpool_avgpool_kernel[grid](
            x, out, C, H, W, HOUT, WOUT, TOTAL,
            BLOCK_16=16,
        )
        return out
