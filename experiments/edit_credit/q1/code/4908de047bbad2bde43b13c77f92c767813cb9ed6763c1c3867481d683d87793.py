import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, w1_ptr, b1_ptr,
    x2_ptr, w2_ptr, b2_ptr,
    out_ptr,
    N, C1, C2, HW, eps,
    BLK: tl.constexpr,
):
    # grid axis 0 covers all output channels [0, C1+C2)
    oc = tl.program_id(0)
    Ctot = C1 + C2
    is1 = oc < C1
    c1 = oc                 # channel index into x1 (valid when is1)
    c2 = oc - C1            # channel index into x2 (valid when not is1)
    total = N * HW
    acc_sum = tl.zeros((BLK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLK,), dtype=tl.float32)
    for off in range(0, total, BLK):
        idx = off + tl.arange(0, BLK)
        mask = idx < total
        n = idx // HW
        s = idx % HW
        a1 = n * C1 * HW + c1 * HW + s
        a2 = n * C2 * HW + c2 * HW + s
        x1v = tl.load(x1_ptr + a1, mask=mask & is1, other=0.0).to(tl.float32)
        x2v = tl.load(x2_ptr + a2, mask=mask & (1 - is1), other=0.0).to(tl.float32)
        x = tl.where(is1, x1v, x2v)
        acc_sum += x
        acc_sq += x * x
    ssum = tl.sum(acc_sum)
    sq = tl.sum(acc_sq)
    mean = ssum / total
    var = sq / total - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    w1 = tl.load(w1_ptr + c1)
    b1 = tl.load(b1_ptr + c1)
    w2 = tl.load(w2_ptr + c2)
    b2 = tl.load(b2_ptr + c2)
    w = tl.where(is1, w1, w2)
    b = tl.where(is1, b1, b2)
    for off in range(0, total, BLK):
        idx = off + tl.arange(0, BLK)
        mask = idx < total
        n = idx // HW
        s = idx % HW
        a1 = n * C1 * HW + c1 * HW + s
        a2 = n * C2 * HW + c2 * HW + s
        x1v = tl.load(x1_ptr + a1, mask=mask & is1, other=0.0).to(tl.float32)
        x2v = tl.load(x2_ptr + a2, mask=mask & (1 - is1), other=0.0).to(tl.float32)
        x = tl.where(is1, x1v, x2v)
        y = (x - mean) * inv_std * w + b
        out_addr = n * Ctot * HW + oc * HW + s
        tl.store(out_ptr + out_addr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        BLK = 1024
        _bn_cat_kernel[(C1 + C2,)](
            x1, self.weight1, self.bias1,
            x2, self.weight2, self.bias2,
            out,
            B, C1, C2, HW, self.eps, BLK=BLK,
        )
        return out
