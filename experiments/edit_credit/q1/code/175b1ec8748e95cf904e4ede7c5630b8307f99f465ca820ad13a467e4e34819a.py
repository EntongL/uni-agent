import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(X, XP,
                 C, HWd,
                 HW: tl.constexpr,
                 HW_BLOCK: tl.constexpr):
    # P[b, c] = mean over the pooled (H*W) window of x[b, c, h, w]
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
                   BLOCK_J: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_K: tl.constexpr):
    # out[b, j, k] = sum_l P[b, j, l] * P[b, l, k]
    # stored to a contiguous [b, j, k] buffer (same flat order as ref.flatten())
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)

    js = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    pj = tl.load(XP + pid_b * C + js)[:, None]          # [BLOCK_J, 1]
    pk = tl.load(XP + pid_b * C + ks)[None, :]          # [1, BLOCK_K]
    acc = tl.zeros((BLOCK_J, BLOCK_K), dtype=tl.float32)
    for lb in tl.range(0, C, BLOCK_L):
        ls = lb + tl.arange(0, BLOCK_L)
        pl = tl.load(XP + pid_b * C + ls)[None, :]      # [1, BLOCK_L]
        acc = tl.dot(pj, pl, acc)                        # [BLOCK_J, BLOCK_K]
    acc = acc * pk                                       # out[b, j, k] = sum_l P[b,j,l]*P[b,l,k]

    base = Out + (pid_b * C + js)[:, None] * C + ks[None, :]
    tl.store(base, acc)


def _pool_matmul(x):
    B, C, H, W = x.shape
    x32 = x.contiguous().to(torch.float32)
    HW = H * W
    xp = torch.empty((B, C), device=x.device, dtype=torch.float32)
    out = torch.empty((B, C, C), device=x.device, dtype=torch.float32)

    HW_BLOCK = min(triton.next_power_of_2(W), 32)
    BJ = 64
    BK = 64
    BL = 64
    _pool_kernel[(B, C)](x32, xp, C, HW, HW=HW, HW_BLOCK=HW_BLOCK)
    _matmul_kernel[(B, triton.cdiv(C, BJ), triton.cdiv(C, BK))](xp, out, C,
                                                               BLOCK_J=BJ, BLOCK_L=BL, BLOCK_K=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        if self.output_size is None or (self.output_size[0] == 1 and self.output_size[1] == 1):
            return _pool_matmul(x)
        xp = torch.nn.functional.adaptive_avg_pool2d(x, self.output_size)
        return torch.matmul(xp, xp)
