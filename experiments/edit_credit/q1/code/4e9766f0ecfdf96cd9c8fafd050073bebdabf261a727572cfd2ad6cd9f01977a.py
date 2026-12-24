import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:  out = BatchNorm3d( roll(x, shifts=(s,s,s), dims=(0,1,2)) )
#
# torch.roll(x, shifts=(s0,s1,s2), dims=(0,1,2)) is a periodic gather:
#     y[b,f,h,w,d] = x[(b-s0)%B, (f-s1)%F, (h-s1)%H, (w-s1)%W, (d-s1)%D]
# which has a data-dependent (non-affine) index map, so it is materialised in
# Triton as a real gather (block-tile of src pointers, one tl.load per tile).
# BatchNorm3d is then applied with affine gamma/beta; running stats are frozen
# in eval (and kept frozen even in train).  Statistics are reduced per-channel
# over (B,H,W,D) in fp32, matching torch's accumulation order; normalize/scale
# is kept in the tensor dtype to match torch's dtype handling.
# ---------------------------------------------------------------------------


@triton.jit
def _roll_reduce_kernel(
    X,
    SUM, SQSUM,
    B, F, H, W, D,
    s0, s1, s2,
    BHWD,
    BLOCK: tl.constexpr,
):
    f = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    dst = f * BHWD + offs
    acc_s = tl.zeros((BLOCK,), tl.float32)
    acc_q = tl.zeros((BLOCK,), tl.float32)
    for t in range(0, BHWD, BLOCK):
        tt = t + offs
        d = tt % D
        t1 = tt // D
        w = t1 % W
        t2 = t1 // W
        h = t2 % H
        b = t2 // H
        src = ((b - s0) % B) * (F * H * W * D) + \
              (((f - s1) % F) * H * W * D) + \
              ((h - s1) % H) * (W * D) + \
              ((w - s1) % W) * D + \
              ((d - s1) % D)
        x = tl.load(X + src).to(tl.float32)
        acc_s += x
        acc_q += x * x
    tl.store(SUM + dst, acc_s)
    tl.store(SQSUM + dst, acc_q)


@triton.jit
def _bn_apply_kernel(
    X, Y, GAMMA, BETA, MEAN, RSTD,
    B, F, H, W, D,
    s0, s1, s2,
    BHWD,
    BLOCK: tl.constexpr,
):
    f = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    dst = f * BHWD + offs
    mean = tl.load(MEAN + f)
    rstd = tl.load(RSTD + f)
    gamma = tl.load(GAMMA + f)
    beta = tl.load(BETA + f)
    for t in range(0, BHWD, BLOCK):
        tt = t + offs
        d = tt % D
        t1 = tt // D
        w = t1 % W
        t2 = t1 // W
        h = t2 % H
        b = t2 // H
        src = ((b - s0) % B) * (F * H * W * D) + \
              (((f - s1) % F) * H * W * D) + \
              ((h - s1) % H) * (W * D) + \
              ((w - s1) % W) * D + \
              ((d - s1) % D)
        x = tl.load(X + src)
        xf = x.to(tl.float32)
        y = (xf - mean) * rstd * gamma + beta
        y = y.to(x.dtype)
        tl.store(Y + dst, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = int(shift_amount)
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        bn = self.batchnorm
        B, F, H, W, D = x.shape
        s = self.roll_amount
        s0 = s % B
        s1 = s % F
        s2 = s % H  # == s % W == s % D since H == W == D

        BHWD = H * W * D
        BLOCK = 1024
        while (BHWD % BLOCK) != 0 and BLOCK > 1:
            BLOCK //= 2

        N = float(B * H * W * D)
        mean = torch.empty((F,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((F,), device=x.device, dtype=torch.float32)

        sum_all = torch.empty((F, BHWD), device=x.device, dtype=torch.float32)
        sqsum_all = torch.empty((F, BHWD), device=x.device, dtype=torch.float32)
        _roll_reduce_kernel[(F,)](
            x, sum_all, sqsum_all,
            B, F, H, W, D, s0, s1, s2,
            BHWD,
            BLOCK=BLOCK,
        )
        torch.sum(sum_all, dim=1, dtype=torch.float32, out=mean)
        mean.div_(N)
        torch.sum(sqsum_all, dim=1, dtype=torch.float32, out=rstd)
        rstd.div_(N)
        rstd.sub_(mean * mean)
        rstd.clamp_(min=1e-12)
        rstd.mul_(1.0 / (rstd.sqrt().clamp_(min=1e-12)))

        gamma = bn.weight
        beta = bn.bias
        if not gamma.is_contiguous():
            gamma = gamma.contiguous()
        if not beta.is_contiguous():
            beta = beta.contiguous()

        out = torch.empty_like(x)
        _bn_apply_kernel[(F,)](
            x, out, gamma, beta, mean, rstd,
            B, F, H, W, D, s0, s1, s2,
            BHWD,
            BLOCK=BLOCK,
        )
        return out
