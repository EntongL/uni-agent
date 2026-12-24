import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, XP,
                 C, H, W,
                 HW: tl.constexpr,
                 BLOCK_W: tl.constexpr,
                 BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    cs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cs < C
    cbase = X + pid_b * C * HW + cs * HW
    w = tl.arange(0, BLOCK_W)[None, :]

    acc = tl.zeros((BLOCK_C, BLOCK_W), dtype=tl.float32)
    for h in range(0, H):
        base = cbase + h * W
        acc += tl.load(base + w, mask=cmask[:, None], other=0.0)

    p = tl.sum(acc, 1) / HW
    tl.store(XP + pid_b * C + cs, p, mask=cmask)


@triton.jit
def _matmul_kernel(XP, Out,
                   C,
                   BLOCK_C: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_k = tl.program_id(2)

    cs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    ks = pid_k * BLOCK_C + tl.arange(0, BLOCK_C)

    pc = tl.load(XP + pid_b * C + cs)        # [BLOCK_C]
    acc = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)
    for jb in range(0, C, BLOCK_J):
        js = jb + tl.arange(0, BLOCK_J)
        pj = tl.load(XP + pid_b * C + js)    # [BLOCK_J]
        pk = tl.load(XP + pid_b * C + ks)    # [BLOCK_C]
        acc += (pj[None, :] * pk[:, None]) * pc[:, None]

    tl.store(Out + (pid_b * C + cs)[:, None] * C + ks[None, :], acc)


def _pool_matmul(x):
    B, C, H, W = x.shape
    x32 = x.contiguous().to(torch.float32)
    HW = H * W
    xp = torch.empty((B, C), device=x.device, dtype=torch.float32)
    out = torch.empty((B, C, C), device=x.device, dtype=torch.float32)

    BLOCK_W = triton.next_power_of_2(HW)
    PC = 32
    PJ = 32
    _pool_kernel[(B, triton.cdiv(C, PC))](x32, xp, C, H, W,
                                          HW=HW, BLOCK_W=BLOCK_W, BLOCK_C=PC)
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
