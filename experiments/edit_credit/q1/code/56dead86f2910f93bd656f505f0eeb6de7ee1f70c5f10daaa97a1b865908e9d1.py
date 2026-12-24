import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_sorted_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    K,
    HW,
    sxm,
    sxn,
    som,
    sok,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N
    base = x_ptr + pid_m * sxm
    x = tl.load(base + offs_n * sxn, mask=mask_n, other=float('-inf'))
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    s = tl.sum(e, 0)
    ls = (x - mx) - tl.log(s)

    work = tl.where(mask_n, ls, float('-inf'))
    for kk in tl.range(0, K):
        mxv = tl.max(work, 0)
        am = tl.argmax(work, 0)
        # scatter into out[m, kk, :, :] flattened over (K, HW) trailing with HW=1 layout
        # out strides: som per m, sok per k; trailing HW contiguous -> index kk*HW + h
        h = am % HW
        tl.store(out_ptr + pid_m * som + kk * sok + h, mxv)
        work = tl.where(offs_n == am, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        N = C * HW
        K = self.k
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)

        # x contiguous: sxm = C*HW, sxn = 1
        sxm = C * HW
        sxn = 1
        # out contiguous (B,K,H,W): som = K*HW, sok = HW
        som = K * HW
        sok = HW

        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        grid = (B,)
        _logsoftmax_topk_sorted_kernel[grid](
            x, out, B, N, K, HW,
            sxm, sxn,
            som, sok,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
