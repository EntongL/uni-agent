import math

import torch
import triton
import triton.language as tl

_PI = math.pi  # Python double constant; identical value to math.pi used by torch.sinc


@triton.jit
def _argmax_sinc_kernel(
    x_ptr, out_ptr,
    C, HW, NPOS,
    PI: tl.constexpr,
):
    # x has shape (B, C, HW) in contiguous memory (B,C,H,W flattened HW=H*W).
    # Reference: torch.argmax(x, dim=1) -> shape (B, HW); each output element
    # out[b, hw] = argmax over the C channels at position (b, hw), i.e.
    # argmax_c x[b, c, hw]  (first-occurrence tie-break), then torch.sinc.
    #
    # Each program owns a strided subset of the NPOS = B*HW positions and
    # loops over them.  Grid is fixed at 256 programs, far below the 65535
    # coreDim ceiling even though NPOS can be 1048576.
    pid = tl.program_id(0)
    NP = tl.num_programs(0)
    INF = float('-inf')

    for p in tl.range(pid, NPOS, NP):
        b = p // HW
        hw = p % HW
        row_base = b * (C * HW) + hw
        # argmax over the C channels (strided by HW in memory), first-occurrence.
        best = INF
        best_c = 0
        for c in tl.range(0, C):
            v = tl.load(x_ptr + row_base + c * HW)
            if v > best:
                best = v
                best_c = c
        # torch.sinc(i) = sin(pi*i)/(pi*i) with sinc(0)=1; select avoids /0.
        i = best_c.to(tl.float32)
        sf = tl.sin(PI * i) / (PI * i)
        y = tl.where(best_c == 0, 1.0, sf)
        tl.store(out_ptr + p, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shp = x.shape
        B = shp[0]
        C = shp[1]
        HW = 1
        for d in shp[2:]:
            HW *= d
        NPOS = B * HW
        out = torch.empty((B, HW), dtype=x.dtype, device=x.device)

        # Fixed grid of 256 programs (well under 65535 coreDim); each program
        # strided-loops over the B*HW positions.
        _argmax_sinc_kernel[(256,)](
            x, out,
            C, HW, NPOS,
            PI=_PI,
        )
        return out
