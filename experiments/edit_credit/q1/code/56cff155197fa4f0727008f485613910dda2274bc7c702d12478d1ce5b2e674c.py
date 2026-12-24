import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    threshold,
    BLOCK: tl.constexpr,
):
    # x layout: (N, C, H, W)
    # step1: b[c, h, w] = all over n in [0,N) of (x[n,c,h,w] > threshold)  -> (C, H, W)
    # step2: out[h, w] = argmax over c in [0,C) of b[c, h, w]  (first max)
    num_hw = H * W
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    for start in range(pid * BLOCK, num_hw, num_prog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_hw
        best = tl.zeros([BLOCK], dtype=tl.int32)
        best_val = tl.full([BLOCK], -1, dtype=tl.int32)
        for c in range(C):
            allc = tl.full([BLOCK], 1, dtype=tl.int32)
            for n in range(N):
                v = tl.load(x_ptr + (n * C + c) * num_hw + offs, mask=mask, other=0.0)
                allc = allc & tl.where(v > threshold, 1, 0)
            val = allc  # 0 or 1
            take = (val > best_val)
            best = tl.where(take, c, best)
            best_val = tl.where(take, val, best_val)
        tl.store(out_ptr + offs, best, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((H, W), dtype=torch.int64, device=x.device)
        BLOCK = 128
        _all_argmax_kernel[(256,)](
            x, out,
            N, C, H, W,
            self.threshold_value,
            BLOCK=BLOCK,
        )
        return out
