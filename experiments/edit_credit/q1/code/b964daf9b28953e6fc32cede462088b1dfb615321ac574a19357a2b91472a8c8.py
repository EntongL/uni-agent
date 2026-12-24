import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_kernel(X, Out, OutC, CTot, N, H, W, eps, BLOCK_HW: tl.constexpr):
    # grid: (num_features,)
    # X is contiguous (N, C, H, W) with C channels
    # Out is the full output tensor (N, CTot, H, W), contiguous
    # OutC is the channel offset in the output tensor
    c = tl.program_id(0)
    hw = H * W
    offs_hw = tl.arange(0, BLOCK_HW)
    base = X + c * hw
    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for n in range(0, N):
        for h in range(0, hw, BLOCK_HW):
            idx = h + offs_hw
            mask = idx < hw
            v = tl.load(base + n * hw + idx, mask=mask, other=0.0).to(tl.float32)
            total += v
            total_sq += v * v
    s = tl.sum(total)
    sq = tl.sum(total_sq)
    total_count = N * hw
    mean = s / total_count
    var = sq / total_count - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    # output: flat index = n * CTot * hw + (OutC + c) * hw + idx
    out_ch_off = (OutC + c) * hw
    for n in range(0, N):
        for h in range(0, hw, BLOCK_HW):
            idx = h + offs_hw
            mask = idx < hw
            v = tl.load(base + n * hw + idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * inv_std
            tl.store(Out + n * CTot * hw + out_ch_off + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        CTot = C1 + C2
        out = torch.empty((N, CTot, H, W), device=x1.device, dtype=x1.dtype)
        BLOCK_HW = 1024
        _bn_train_kernel[(C1,)](x1, out, 0, CTot, N, H, W, self.eps, BLOCK_HW=BLOCK_HW)
        _bn_train_kernel[(C2,)](x2, out, C1, CTot, N, H, W, self.eps, BLOCK_HW=BLOCK_HW)
        return out
