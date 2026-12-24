import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    total, nprog,
):
    pid = tl.program_id(0)
    stride = total // nprog
    start = pid * stride
    end = (pid + 1) * stride
    if pid == nprog - 1:
        end = total

    for idx in tl.range(start, end):
        o = idx % OW
        rr = idx // OW
        c = rr % C
        r = rr // C
        b = r // OH
        r = r % OH

        xh = r * 3
        xw = o * 5
        base = (b * C + c) * H * W + xh * W + xw

        # Unrolled scalar max-pool over the (3,5) window.
        v00 = tl.load(X + base + 0 * W + 0)
        v01 = tl.load(X + base + 0 * W + 1)
        v02 = tl.load(X + base + 0 * W + 2)
        v03 = tl.load(X + base + 0 * W + 3)
        v04 = tl.load(X + base + 0 * W + 4)
        v10 = tl.load(X + base + 1 * W + 0)
        v11 = tl.load(X + base + 1 * W + 1)
        v12 = tl.load(X + base + 1 * W + 2)
        v13 = tl.load(X + base + 1 * W + 3)
        v14 = tl.load(X + base + 1 * W + 4)
        v20 = tl.load(X + base + 2 * W + 0)
        v21 = tl.load(X + base + 2 * W + 1)
        v22 = tl.load(X + base + 2 * W + 2)
        v23 = tl.load(X + base + 2 * W + 3)
        v24 = tl.load(X + base + 2 * W + 4)

        m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v02, v03))
        m = tl.maximum(m, tl.maximum(v10, v11))
        m = tl.maximum(m, tl.maximum(v12, v13))
        m = tl.maximum(m, tl.maximum(v14, v20))
        m = tl.maximum(m, tl.maximum(v21, v22))
        m = tl.maximum(m, tl.maximum(v23, v24))
        m = tl.maximum(m, v04)

        # LeakyReLU(0.01)
        m = tl.where(m > 0.0, m, 0.01 * m)
        # ELU(1.0, alpha=1.0)
        res = tl.where(m > 0.0, m, tl.exp(m) - 1.0)

        optr = OUT + ((b * C + c) * OH + r) * OW + o
        tl.store(optr, res)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        KH, KW = self.kh, self.kw
        OH = H - KH + 1
        OW = W - KW + 1
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        total = B * C * OH * OW
        nprog = 2048
        if nprog > total:
            nprog = total
        _maxpool_leakyrelu_elu_kernel[(nprog,)](
            x, out, B, C, H, W, OH, OW, total, nprog
        )
        return out
