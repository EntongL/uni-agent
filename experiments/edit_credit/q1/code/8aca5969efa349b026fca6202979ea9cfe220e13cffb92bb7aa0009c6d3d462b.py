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
    out_len,      # ceil((T - KS) / STRIDE) + 1
    KOFFS,        # number of offset groups (constexpr-ish int)
    KS_eff,       # effective kernel size per offset
    OUT_BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)   # batch*in_features index
    pid1 = tl.program_id(1)   # output chunk index

    base = x_ptr + pid0.to(tl.int64) * T
    obase = out_ptr + pid0.to(tl.int64) * out_len

    o0 = pid1 * OUT_BLOCK
    o_idx = o0 + tl.arange(0, OUT_BLOCK)
    o_mask = o_idx < out_len

    total = 0.0
    denom = KS * KOFFS

    for k in tl.range(0, KOFFS):
        for i in tl.range(0, KS_eff):
            src_pos = o_idx * STRIDE + i + k
            s_mask = o_mask & (src_pos < T)
            xv = tl.load(base + src_pos, mask=s_mask, other=0.0)
            xv = tl.where(tl.abs(xv) > L, xv, 0.0)
            total += xv
        total = total / KS_eff
    total = total / KOFFS

    tl.store(obase + o_idx, total, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.L = abs(self.lambd)
        self.KS = int(kernel_size)
        self.STRIDE = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        KS = self.KS
        STRIDE = self.STRIDE
        out_len = (T - KS) // STRIDE + 1
        out = torch.empty((B, C, out_len), dtype=x.dtype, device=x.device)

        # exact partition of C channels into KOFFS equal offset groups
        # KS_eff * KOFFS == C,  KOFFS == C // gcd(C, KS)
        g = math.gcd(C, KS)
        KS_eff = KS // g
        KOFFS = C // g

        OUT_BLOCK = 64
        num_chunks = (out_len + OUT_BLOCK - 1) // OUT_BLOCK
        grid = (B * C, num_chunks)

        _hardshrink_avgpool1d_kernel[grid](
            x, out, T, self.L, KS, STRIDE, out_len,
            KOFFS, KS_eff,
            OUT_BLOCK=OUT_BLOCK,
        )
        return out
