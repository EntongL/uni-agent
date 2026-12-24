import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    T,            # time_steps
    L,            # abs(lambd) threshold
    KS,           # kernel_size
    STRIDE,       # stride
    out_len,      # (T - KS) // STRIDE + 1
    KS_eff,       # effective kernel size per offset (KS // gcd(C, KS))
    OB: tl.constexpr,
    RC: tl.constexpr,
):
    pid = tl.program_id(0)
    rblk = pid % RC
    oc = pid // RC
    r = rblk * OB + tl.arange(0, OB)
    r_m = r < T
    o = oc * OB + tl.arange(0, OB)
    o_m = o < out_len
    total = tl.zeros((OB, OB), dtype=x_ptr.dtype.element_ty)
    for i in tl.static_range(KS_eff):
        pos = o[None, :] * STRIDE + i
        m = r_m[:, None] & o_m[None, :] & (pos < T)
        xv = tl.load(x_ptr + r[:, None].to(tl.int64) + pos, mask=m, other=0.0)
        total += tl.where(tl.abs(xv) > L, xv, 0.0)
    total = total / KS
    tl.store(out_ptr + r[:, None].to(tl.int64) + o[None, :], total,
             mask=r_m[:, None] & o_m[None, :])


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.L = abs(float(hardshrink_lambda))
        self.KS = int(kernel_size)
        self.STRIDE = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        KS = self.KS
        STRIDE = self.STRIDE
        out_len = (T - KS) // STRIDE + 1
        x2 = x.reshape(-1, T)
        out2 = torch.empty((B * C, out_len), dtype=x.dtype, device=x.device)
        g = math.gcd(C, KS)
        KS_eff = KS // g
        OB = 16
        RC = 32
        _hardshrink_avgpool1d_kernel[(B * C * RC,)](
            x2, out2, T, self.L, KS, STRIDE, out_len, KS_eff,
            OB=OB, RC=RC,
        )
        return out2.reshape(B, C, out_len)
