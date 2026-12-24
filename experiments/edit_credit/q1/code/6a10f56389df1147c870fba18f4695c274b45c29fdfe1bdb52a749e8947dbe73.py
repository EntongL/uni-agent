import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ls_topk_kernel(
    x_ptr,
    out_ptr,
    C, HW,
    K,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # program_id(0) = (b * HW + hw)  flattened row index
    pid = tl.program_id(0)
    HW_dyn = HW
    b = pid // HW_dyn
    hw = pid % HW_dyn

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    row_base = x_ptr + pid * C
    x = tl.load(row_base + offs_c, mask=mask_c, other=float("-inf"))

    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    logsm = x - xmax - tl.log(s)

    # rank[c] = #elements strictly greater, ties broken by lower index first
    gt_cnt = tl.sum((logsm[:, None] > logsm[None, :]) |
                    ((logsm[:, None] == logsm[None, :]) & (offs_c[:, None] < offs_c[None, :])), 1)

    # out[r] = logsm[c] where gt_cnt[c] == r, for r in [0,K)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    # match[c, r] = (gt_cnt[c] == r)
    match = (gt_cnt[:, None] == offs_k[None, :]) & mask_c[:, None] & mask_k[None, :]
    vals = tl.sum(tl.where(match, logsm[:, None], 0.0), 0)  # shape [BLOCK_K]

    out_base = out_ptr + pid * K
    tl.store(out_base + offs_k, vals, mask=mask_k)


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
        BLOCK_K = triton.next_power_of_2(K)
        grid = (B * HW,)
        _ls_topk_kernel[grid](xperm, out, C, HW, K, BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K)
        out = out.reshape(B, HW, K)
        res = torch.permute(out, (0, 2, 1)).reshape(B, K, H, W)
        return res
