import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgp_rs_row_loop(Xp, Op, L, OL):
    r = tl.program_id(0)
    base = r * L
    for o in tl.range(OL):
        j0 = 2 * o - 1
        j1 = 2 * o
        j2 = 2 * o + 1
        in0 = (j0 >= 0) & (j0 < L)
        in1 = (j1 >= 0) & (j1 < L)
        in2 = (j2 >= 0) & (j2 < L)
        v0 = tl.where(in0, tl.rsqrt(tl.abs(tl.load(Xp + base + j0, mask=in0, other=0.0)) + 1e-5), 0.0)
        v1 = tl.where(in1, tl.rsqrt(tl.abs(tl.load(Xp + base + j1, mask=in1, other=0.0)) + 1e-5), 0.0)
        v2 = tl.where(in2, tl.rsqrt(tl.abs(tl.load(Xp + base + j2, mask=in2, other=0.0)) + 1e-5), 0.0)
        cnt = in0.to(tl.float32) + in1.to(tl.float32) + in2.to(tl.float32)
        tl.store(Op + base + o, (v0 + v1 + v2) / cnt)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        KS = self.kernel_size
        ST = self.stride
        PD = self.padding
        OL = (L + 2 * PD - KS) // ST + 1
        if (KS, ST, PD) != (3, 2, 1):
            xp = torch.rsqrt(x.abs() + 1e-5)
            xp = xp.view(-1, L)
            outp = torch.empty((B * C, OL), device=x.device, dtype=x.dtype)
            _avgp_rs_generic[(B * C,)](xp, outp, L, OL, KS, ST, PD)
            return outp.view(B, C, OL)
        outp = torch.empty((B * C, OL), device=x.device, dtype=x.dtype)
        _avgp_rs_row_loop[(B * C,)](x, outp, L, OL)
        return outp.view(B, C, OL)


@triton.jit
def _avgp_rs_generic(Xp, Op, L, OL, KS, ST, PD):
    r = tl.program_id(0)
    base = r * L
    for o in tl.range(OL):
        acc = tl.zeros((), tl.float32)
        cnt = tl.zeros((), tl.float32)
        for k in tl.range(KS):
            j = o * ST + k - PD
            inb = (j >= 0) & (j < L)
            acc += tl.where(inb, tl.rsqrt(tl.abs(tl.load(Xp + base + j, mask=inb, other=0.0)) + 1e-5), 0.0)
            cnt += inb.to(tl.float32)
        tl.store(Op + base + o, acc / cnt)
