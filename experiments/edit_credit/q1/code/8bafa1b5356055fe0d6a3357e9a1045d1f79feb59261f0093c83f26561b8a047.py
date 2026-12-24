import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(Xp, Op,
                            k,
                            B, HW, C,
                            sC, sHW, sB,
                            CBLK: tl.constexpr):
    # program handles one (b, hw) row over C.
    pid = tl.program_id(0)
    hw = pid % HW
    b = pid // HW

    base = b * sB + hw * sHW
    offs_c = tl.arange(0, CBLK)
    cmask = offs_c < C
    ptrs = Xp + base + offs_c * sC
    xvec = tl.load(ptrs, mask=cmask, other=float("-inf"))

    xmax = tl.max(xvec, 0)
    exvec = tl.exp(xvec - xmax)
    lse = tl.sum(exvec, 0)
    lse_safe = tl.where(lse > 0.0, lse, 1.0)
    logl = tl.log(lse_safe)
    lsvec = xvec - (xmax + logl)

    # out layout (B, k, H, W): element (b, i, h, w). hw = h*W+w.
    # We only know hw here; need to write into out at (b, i, hw) in a (B,k,HW) view.
    # Op is a (B, k, HW) contiguous buffer; index = b*(k*HW) + i*HW + hw.
    obase = b * (k * HW) + hw
    for i in tl.range(0, k):
        mx = tl.max(lsvec, 0)
        am = tl.argmax(lsvec, 0)
        tl.store(Op + obase + i * HW, mx)
        lsvec = tl.where(offs_c == am, float("-inf"), lsvec)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        # x strides (contiguous NHWC? no, NCHW contiguous): sB=C*HW, sC=HW, sHW=1
        sB = C * HW
        sC = HW
        sHW = 1

        CBLK = triton.next_power_of_2(max(C, 1))
        outbuf = torch.empty((B, self.k, HW), device=x.device, dtype=x.dtype)
        grid = (B * HW,)
        _logsoftmax_topk_kernel[grid](x, outbuf,
                                      self.k, B, HW, C,
                                      sC, sHW, sB,
                                      CBLK=CBLK)
        # (B, k, HW) -> (B, k, H, W)
        out = outbuf.view(B, self.k, H, W)
        return out
