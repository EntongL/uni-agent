import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ls_topk_kernel(
    x_ptr,
    out_ptr,
    C, K,
    BLOCK_C: tl.constexpr,
):
    # one program per row (b*HW+hw). row stored contiguously in C.
    pid = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    row_base = x_ptr + pid * C
    x = tl.load(row_base + offs_c, mask=mask_c, other=float("-inf"))

    # log_softmax along C
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    logsm = x - xmax - tl.log(s)

    # iterative masked-max extraction, K largest, ties -> lower index first
    work = logsm
    for r in range(0, K):
        # current max value
        mval = tl.max(work, 0)
        # lowest index achieving mval
        ismax = (work == mval) & mask_c
        idx_f = tl.where(ismax, offs_c.to(tl.float32), 1e30)
        cmin = tl.min(idx_f, 0)
        pick = (offs_c.to(tl.float32) == cmin)
        # store value at rank r
        tl.store(out_ptr + pid * K + r, mval)
        # remove picked element
        work = tl.where(pick, float("-inf"), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.k
        xperm = torch.permute(x, (0, 2, 3, 1)).contiguous().reshape(B * HW, C)
        out = torch.empty((B * HW, K), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * HW,)
        _ls_topk_kernel[grid](xperm, out, C, K, BLOCK_C=BLOCK_C)
        out = out.reshape(B, HW, K)
        res = torch.permute(out, (0, 2, 1)).reshape(B, K, H, W)
        return res
