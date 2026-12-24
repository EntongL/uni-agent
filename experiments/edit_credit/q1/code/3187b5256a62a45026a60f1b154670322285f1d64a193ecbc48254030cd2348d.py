import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, XP,
                 C, H, W,
                 HW: tl.constexpr,
                 HW_BLOCK: tl.constexpr,
                 BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    cs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cs < C
    cbase = X + pid_b * C * HW + cs * HW

    s0 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s1 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s3 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s4 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s5 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s6 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    s7 = tl.zeros((BLOCK_C, HW_BLOCK), dtype=tl.float32)
    for h in range(0, H):
        base = cbase + h * W
        off = tl.arange(0, HW_BLOCK)[None, :]
        s0 += tl.load(base + off, mask=cmask[:, None], other=0.0)
        s1 += tl.load(base + (W + off), mask=cmask[:, None], other=0.0)
        s2 += tl.load(base + (2 * W + off), mask=cmask[:, None], other=0.0)
        s3 += tl.load(base + (3 * W + off), mask=cmask[:, None], other=0.0)
        s4 += tl.load(base + (4 * W + off), mask=cmask[:, None], other=0.0)
        s5 += tl.load(base + (5 * W + off), mask=cmask[:, None], other=0.0)
        s6 += tl.load(base + (6 * W + off), mask=cmask[:, None], other=0.0)
        s7 += tl.load(base + (7 * W + off), mask=cmask[:, None], other=0.0)

    S = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7
    p = tl.sum(S, 1) / HW
    tl.store(XP + pid_b * C + cs, p, mask=cmask)


@triton.jit
def _matmul_kernel(XP, Out,
                   C,
                   BLOCK_C: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_k = tl.program_id(2)

    cs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cs_ok = cs < C
    ks = pid_k * BLOCK_C + tl.arange(0, BLOCK_C)
    ks_ok = ks < C

    acc = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)
    for jb in range(0, C, BLOCK_J):
        js = jb + tl.arange(0, BLOCK_J)
        jmask = js < C
        pc = tl.load(XP + pid_b * C + cs, mask=cs_ok, other=0.0)      # [BLOCK_C]
        pj = tl.load(XP + pid_b * C + js, mask=jmask, other=0.0)      # [BLOCK_J]
        pk = tl.load(XP + pid_b * C + ks, mask=ks_ok, other=0.0)      # [BLOCK_C]
        prod = pj[None, :] * pk[:, None]
        acc += prod * pc[:, None]

    omask = cs_ok[:, None] & ks_ok[None, :]
    tl.store(Out + (pid_b * C + cs)[:, None] * C + ks[None, :], acc, mask=omask)


def _pool_matmul(x):
    B, C, H, W = x.shape
    x32 = x.contiguous().to(torch.float32)
    HW = H * W
    xp = torch.empty((B, C), device=x.device, dtype=torch.float32)
    out = torch.empty((B, C, C), device=x.device, dtype=torch.float32)

    HW_BLOCK = max(triton.next_power_of_2(W), 8)
    PC = 32
    PJ = 32
    _pool_kernel[(B, triton.cdiv(C, PC))](x32, xp, C, H, W,
                                          HW=HW, HW_BLOCK=HW_BLOCK, BLOCK_C=PC)
    _matmul_kernel[(B, triton.cdiv(C, PC), triton.cdiv(C, PC))](xp, out, C,
                                                                BLOCK_C=PC, BLOCK_J=PJ)
    return out.view(B, C, 1, C)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        if self.output_size is None or (self.output_size[0] == 1 and self.output_size[1] == 1):
            return _pool_matmul(x)
        xp = torch.nn.functional.adaptive_avg_pool2d(x, self.output_size)
        return torch.matmul(xp, xp)
