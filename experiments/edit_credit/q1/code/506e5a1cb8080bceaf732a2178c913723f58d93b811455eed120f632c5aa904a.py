import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    src_ptr, w_ptr, b_ptr,
    out_ptr,
    N, C, HW, eps,
    BLK: tl.constexpr,
):
    # grid axis 0 covers all output channels [0, C)
    oc = tl.program_id(0)
    total = N * HW
    acc_sum = tl.zeros((BLK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLK,), dtype=tl.float32)
    for off in range(0, total, BLK):
        idx = off + tl.arange(0, BLK)
        mask = idx < total
        n = idx // HW
        s = idx % HW
        addr = n * C * HW + oc * HW + s
        x = tl.load(src_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        acc_sum += x
        acc_sq += x * x
    ssum = tl.sum(acc_sum)
    sq = tl.sum(acc_sq)
    mean = ssum / total
    var = sq / total - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + oc)
    b = tl.load(b_ptr + oc)
    for off in range(0, total, BLK):
        idx = off + tl.arange(0, BLK)
        mask = idx < total
        n = idx // HW
        s = idx % HW
        addr = n * C * HW + oc * HW + s
        x = tl.load(src_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv_std * w + b
        out_addr = n * C * HW + oc * HW + s
        tl.store(out_ptr + out_addr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        C = num_features1 + num_features2
        self.register_buffer('weight', torch.ones(C))
        self.register_buffer('bias', torch.zeros(C))
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        C = C1 + C2
        HW = H * W
        # build a single contiguous (B, C, H, W) source by stacking along channel
        src = torch.cat([x1, x2], dim=1)
        out = torch.empty_like(src)
        BLK = 1024
        _bn_cat_kernel[(C,)](
            src, self.weight, self.bias,
            out,
            B, C, HW, self.eps, BLK=BLK,
        )
        return out
