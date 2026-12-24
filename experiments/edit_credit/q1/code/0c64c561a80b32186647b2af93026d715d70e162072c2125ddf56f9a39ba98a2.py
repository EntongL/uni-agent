import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, XP,
                 C, HWd,
                 HW: tl.constexpr,
                 HW_BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = X + pid_b * C * HW + pid_c * HW
    acc = tl.zeros((HW_BLOCK,), dtype=tl.float32)
    for h in tl.range(0, HWd, HW_BLOCK):
        acc += tl.load(base + h + tl.arange(0, HW_BLOCK))
    p = tl.sum(acc, 0) / HW
    tl.store(XP + pid_b * C + pid_c, p)


@triton.jit
def _matmul_kernel(XP, Out,
                   C,
                   BLOCK_C: tl.constexpr, BLOCK_J: tl.constexpr):
    # logical value  out[b, j, k] = sum_l P[b, j, l] * P[b, l, k]
    # stored in the flat contiguous memory order of torch.matmul(xp, xp):
    #   out_flat[b, k, j] = out[b, j, k]   (last index j is contiguous)
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)

    js = pid_j * BLOCK_C + tl.arange(0, BLOCK_C)
    ks = pid_k * BLOCK_C + tl.arange(0, BLOCK_C)

    pj = tl.load(XP + pid_b * C + js)        # [BLOCK_C]  P[b, j, :]
    acc = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)
    for lb in range(0, C, BLOCK_J):
        ls = lb + tl.arange(0, BLOCK_J)
        pl = tl.load(XP + pid_b * C + ls)    # [BLOCK_J]  P[b, l, :]
        pk = tl.load(XP + pid_b * C + ks)    # [BLOCK_C]  P[b, k, :]
        acc += (pl[None, :] * pk[:, None]) * pj[:, None]   # [j, k]

    # out_flat[b, k, j] = acc[j, k]  ->  row k, col j
    base = Out + (pid_b * C + ks)[:, None] * C + js[None, :]
    tl.store(base, acc.T)


def _pool_matmul(x):
    B, C, H, W = x.shape
    x32 = x.contiguous().to(torch.float32)
    HW = H * W
    xp = torch.empty((B, C), device=x.device, dtype=torch.float32)
    # flat buffer matching the contiguous 4D matmul memory order [b, k, j]
    out_flat = torch.empty((B, C * C, 1), device=x.device, dtype=torch.float32)

    HW_BLOCK = min(triton.next_power_of_2(W), 32)
    PC = 32
    PJ = 32
    _pool_kernel[(B, C)](x32, xp, C, HW, HW=HW, HW_BLOCK=HW_BLOCK)
    _matmul_kernel[(B, triton.cdiv(C, PC), triton.cdiv(C, PC))](xp, out_flat, C,
                                                                BLOCK_C=PC, BLOCK_J=PJ)
    return out_flat.view(B, C, 1, C)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        if self.output_size is None or (self.output_size[0] == 1 and self.output_size[1] == 1):
            return _pool_matmul(x)
        xp = torch.nn.functional.adaptive_avg_pool2d(x, self.output_size)
        return torch.matmul(xp, xp)
