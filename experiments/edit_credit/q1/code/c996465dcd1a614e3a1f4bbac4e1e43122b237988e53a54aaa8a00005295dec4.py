import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_fullmean_kernel(xp, tp, outp, numel, BLOCK_SIZE: tl.constexpr):
    # exact full-tensor mean of |neg(x) - target| = mean(|x + target|)
    # (|neg(x) - t| == |-(x + t)| == |x + t|), no host .item(), no .tolist()
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    cnt = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, numel, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        xv = tl.load(xp + offs, mask=m, other=0.0)
        tv = tl.load(tp + offs, mask=m, other=0.0)
        acc += tl.abs(xv + tv)
        cnt += tl.where(m, 1.0, 0.0)
    num = tl.sum(acc)
    den = tl.sum(cnt)
    tl.store(outp, num / den)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        out = torch.empty(1, dtype=torch.float32, device=x.device)
        _neg_l1_fullmean_kernel[(1,)](x, target, out, numel, BLOCK_SIZE=1024)
        return out
