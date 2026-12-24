import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, HW_PER_BATCH, TOTAL_BATCH_HW, BLOCK: tl.constexpr):
    # X shape: [B, 3, H, W], OUT same shape
    # Softmax over dim 1 (size 3).
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total_positions = TOTAL_BATCH_HW
    chunk = total_positions // num_progs
    start = pid * chunk
    end = start + chunk
    if pid == num_progs - 1:
        end = total_positions

    for p0 in range(start, end, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mask = p < end
        b = p // HW_PER_BATCH
        hw = p % HW_PER_BATCH
        base = b * 3 * HW_PER_BATCH + hw
        x0 = tl.load(X + base + 0 * HW_PER_BATCH, mask=mask, other=0)
        x1 = tl.load(X + base + 1 * HW_PER_BATCH, mask=mask, other=0)
        x2 = tl.load(X + base + 2 * HW_PER_BATCH, mask=mask, other=0)
        # tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
        e0p = tl.exp(x0)
        e0m = tl.exp(-x0)
        e1p = tl.exp(x1)
        e1m = tl.exp(-x1)
        e2p = tl.exp(x2)
        e2m = tl.exp(-x2)
        t0 = (e0p - e0m) / (e0p + e0m)
        t1 = (e1p - e1m) / (e1p + e1m)
        t2 = (e2p - e2m) / (e2p + e2m)
        s0 = tl.exp(t0)
        s1 = tl.exp(t1)
        s2 = tl.exp(t2)
        sm = s0 + s1 + s2
        tl.store(OUT + base + 0 * HW_PER_BATCH, s0 / sm, mask=mask)
        tl.store(OUT + base + 1 * HW_PER_BATCH, s1 / sm, mask=mask)
        tl.store(OUT + base + 2 * HW_PER_BATCH, s2 / sm, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        hw_per_batch = H * W
        total_positions = B * hw_per_batch
        BLOCK = 256
        grid = (256,)
        _tanh_softmax_kernel[grid](x, out, hw_per_batch, total_positions, BLOCK=BLOCK)
        return out
