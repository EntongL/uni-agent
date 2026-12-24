import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    x_ptr, out_ptr,
    N, C, IH, IW, OH, OW,
    sN, sC, sH, sW,
    sON, sOC, sOH, sOW,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C * OH * OW)
    rem = pid % (C * OH * OW)
    c = rem // (OH * OW)
    rem2 = rem % (OH * OW)
    oh = rem2 // OW
    ow = rem2 % OW

    h0 = (oh * IH) // OH
    h1 = tl.minimum(((oh + 1) * IH + (OH - 1)) // OH, IH)
    w0 = (ow * IW) // OW
    w1 = tl.minimum(((ow + 1) * IW + (OW - 1)) // OW, IW)

    hh = h1 - h0
    ww = w1 - w0

    base = x_ptr + n * sN + c * sC

    hr = tl.arange(0, TILE)
    total = 0.0
    for h in tl.range(h0, h1):
        ssum = tl.zeros((TILE,), dtype=tl.float32)
        for woff0 in tl.range(0, ww, TILE):
            wi = woff0 + hr
            wmask = wi < ww
            widx = w0 + wi
            ptrs = base + (h * sH) + (widx * sW)
            vals = tl.load(ptrs, mask=wmask, other=0.0)
            ssum += vals.to(tl.float32)
        total += tl.sum(ssum, 0)

    mean = total / (hh * ww)
    val = tl.maximum(mean, 0.0)

    optr = out_ptr + n * sON + c * sOC + oh * sOH + ow * sOW
    tl.store(optr, val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, IH, IW = x.shape
        OH, OW = self.oh, self.ow
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        sN = C * IH * IW
        sC = IH * IW
        sH = IW
        sW = 1
        sON = C * OH * OW
        sOC = OH * OW
        sOH = OW
        sOW = 1

        maxww = (IW + OW - 1) // OW
        TT = max(1, triton.next_power_of_2(max(maxww, 1)))
        TT = min(TT, 1024)

        total = N * C * OH * OW
        grid = (total,)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, out,
            N, C, IH, IW, OH, OW,
            sN, sC, sH, sW,
            sON, sOC, sOH, sOW,
            TILE=TT,
        )
        return out
