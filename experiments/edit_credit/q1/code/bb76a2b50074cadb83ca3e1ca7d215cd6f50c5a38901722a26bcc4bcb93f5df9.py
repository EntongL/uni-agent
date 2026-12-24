import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_kernel(x_ptr, h_ptr, L, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs)
    tl.store(h_ptr + offs, tl.where(tl.abs(v) > L, v, 0.0))


@triton.jit
def _avgpool1d_kernel(h_ptr, o_ptr, T, out_len, KS, STRIDE,
                      OB: tl.constexpr, OT: tl.constexpr):
    rp = tl.program_id(0)
    tp = tl.program_id(1)
    rbase = rp.to(tl.int64) * T
    obase = rp.to(tl.int64) * out_len
    ob = tp * OB + tl.arange(0, OB)
    obm = ob < out_len
    total = tl.zeros((OB, OT), dtype=h_ptr.dtype.element_ty)
    for k in tl.range(0, KS):
        pos = ob[None, :] * STRIDE + tl.arange(0, OT)[None, :] + k
        m = (pos < T)[None, :] & obm[:, None]
        v = tl.load(h_ptr + rbase + pos, mask=m, other=0.0)
        total += v
    total = total / KS
    tl.store(o_ptr + obase + ob[:, None] * T + tl.arange(0, OT)[None, :],
             total, mask=obm[:, None])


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
        h = torch.empty_like(x)
        x2 = x.view(-1, T)
        h2 = h.view(-1, T)
        o2 = torch.empty((B * C, out_len), dtype=x.dtype, device=x.device)
        _hardshrink_kernel[(triton.cdiv(x.numel(), 1024),)](
            x2, h2, self.L, BLOCK=1024)
        OB, OT = 8, 64
        _avgpool1d_kernel[(B * C, triton.cdiv(out_len, OB))](
            h2, o2, T, out_len, KS, STRIDE, OB=OB, OT=OT)
        return o2.reshape(B, C, out_len)
