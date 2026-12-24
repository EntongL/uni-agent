import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ls_topk_kernel(
    x_ptr,
    out_ptr,
    C, HW, K,
    BLOCK_C: tl.constexpr,
):
    # grid: (B, HW).  x layout (B, C, HW) contiguous: addr(b,c,hw)=b*C*HW + c*HW + hw
    # out layout (B, K, HW) contiguous: addr(b,k,hw)=b*K*HW + k*HW + hw
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    xrow = x_ptr + pid_b * C * HW + pid_hw
    x = tl.load(xrow + offs_c * HW, mask=mask_c, other=float("-inf"))

    # log_softmax along C
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    logsm = x - xmax - tl.log(s)

    # iterative masked-max extraction: K largest, ties -> lower index first
    work = logsm
    orow = out_ptr + pid_b * K * HW + pid_hw
    for r in range(0, K):
        mval = tl.max(work, 0)
        ismax = (work == mval) & mask_c
        idx_f = tl.where(ismax, offs_c.to(tl.float32), 1e30)
        cmin = tl.min(idx_f, 0)
        pick = (offs_c.to(tl.float32) == cmin)
        tl.store(orow + r * HW, mval)
        work = tl.where(pick, float("-inf"), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.k
        x = x.contiguous()
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B, HW)
        _ls_topk_kernel[grid](x, out, C, HW, K, BLOCK_C=BLOCK_C)
        return out
