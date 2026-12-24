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
    # program_id(0) = (b * HW + hw)  flattened row index
    pid = tl.program_id(0)
    HW_dyn = HW
    b = pid // HW_dyn
    hw = pid % HW_dyn

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    row_base = x_ptr + (b * HW_dyn + hw) * C
    # gather column c, position hw  -> address (b*C+c)*HW + hw
    addr = row_base + offs_c * HW_dyn
    x = tl.load(addr, mask=mask_c, other=float("-inf"))

    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    logsm = x - xmax - tl.log(s)

    # rank each element by how many strictly greater elements exist; ties by lower index
    gt_cnt = tl.sum((logsm[:, None] > logsm[None, :]) |
                    ((logsm[:, None] == logsm[None, :]) & (offs_c[:, None] < offs_c[None, :])), 1)
    # gt_cnt[c] = number of elements strictly greater, or equal with lower index
    # top-K largest => gt_cnt < K, in descending value order rank = gt_cnt

    # build value at rank r: sum of logsm[c] where gt_cnt[c]==r
    out_base = out_ptr + (b * K + 0) * HW_dyn + hw
    # iterate ranks
    for r in tl.static_range(K):
        sel = (gt_cnt == r) & mask_c
        val = tl.sum(tl.where(sel, logsm, 0.0), 0)
        tl.store(out_base + r * HW_dyn, val)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.k
        # permute to (B, HW, C) contiguous so row is contiguous in C
        xperm = torch.permute(x, (0, 2, 3, 1)).contiguous()
        xperm = xperm.reshape(B * HW, C)
        out = torch.empty((B * HW, K), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * HW,)
        _ls_topk_kernel[grid](xperm, out, C, HW, K, BLOCK_C=BLOCK_C)
        # out[b*HW+hw, r] ; want result[b, r, hw] -> shape (B, HW, K) then permute
        out = out.reshape(B, HW, K)
        res = torch.permute(out, (0, 2, 1)).reshape(B, K, H, W)
        return res
