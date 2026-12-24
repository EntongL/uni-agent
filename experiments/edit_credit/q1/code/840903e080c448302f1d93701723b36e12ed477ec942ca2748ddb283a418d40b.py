import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _axis_mean_softmax_kernel(x_ptr, out_ptr, N, K, HW,
                              BN: tl.constexpr, BK: tl.constexpr):
    # Reference semantics on contiguous layout (N, C=K, H*W):
    #   m[n] = torch.mean(x, dim=1) -> (N, K, HW), mean over HW
    #   y[n] = F.softmax(m, dim=1)  -> softmax over K for every HW element
    # Per element (n, j, h): out = exp(m[n,j] - M[n]) / sum_i exp(m[n,i]-M[n])
    # where m[n,j] = mean_h x[n,j,h].  HW elements are identical within (n,j).
    #
    # 2D block tile: rows = N, cols = reduction axis K (power of 2).
    # Flat in-batch stride for HW lane 0 = K*HW; HW-lane stride = 1.
    pid = tl.program_id(0)
    r0 = pid * BN
    offs_n = r0 + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    nm = offs_n < N
    km = offs_k < K
    mask2 = nm[:, None] & km[None, :]
    # 2D base tile: [BN, BK] over HW-lane-0 slots
    base2 = x_ptr + offs_n[:, None] * (K * HW) + offs_k[None, :] * HW
    # accumulate HW mean via power-of-2 lane tiles of [BN, BK]
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    for lane in tl.range(0, HW):
        vals = tl.load(base2 + lane, mask=mask2, other=0.0)
        acc += vals.to(tl.float32)
    mlog = acc / (HW.to(tl.float32))            # [BN, BK] HW-mean logit
    # numerical-stable softmax over K
    mx = tl.max(mlog, axis=1)                   # [BN]
    mx_safe = tl.where(nm, mx, 0.0)
    e = tl.exp(mlog - mx_safe[:, None])
    s = tl.sum(e, axis=1)                       # [BN]
    s_safe = tl.where(s > 0.0, s, 1.0)
    p = e / s_safe[:, None]                     # [BN, BK] in [0,1]
    # expand the HW dim and scatter store every HW element of (n,j)
    offs_hw = tl.arange(0, HW)
    mask3 = nm[:, None, None] & km[None, :, None]
    off3 = (offs_n[:, None, None] * (K * HW)
            + offs_k[None, :, None] * HW
            + offs_hw[None, None, :])
    tl.store(out_ptr + off3, p[:, :, None], mask=mask3)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, C, H, W), dtype=x.dtype, device=x.device)
        K = C  # reduction axis size (== num_classes==1 for this op)
        BN = max(1, min(64, triton.next_power_of_2(N)))
        BK = max(1, triton.next_power_of_2(K))
        grid0 = triton.cdiv(N, BN)
        _axis_mean_softmax_kernel[(grid0,)](
            x, out, N, K, HW, BN=BN, BK=BK,
        )
        return out
