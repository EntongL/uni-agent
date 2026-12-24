import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, HW_PER_BATCH, TOTAL_BATCH_HW, BLOCK: tl.constexpr):
    # X shape: [B, 3, H, W], OUT same shape
    # Softmax over dim 1 (size 3).
    # Each program handles a contiguous chunk of the flattened [B*H*W] space.
    # For each position (b, h, w), load x[b, 0, h, w], x[b, 1, h, w], x[b, 2, h, w]
    # compute tanh, then softmax over the 3 values, write to out.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # total positions = B * H * W
    total_positions = TOTAL_BATCH_HW
    chunk = total_positions // num_progs
    start = pid * chunk
    end = start + chunk
    if pid == num_progs - 1:
        end = total_positions

    # For each position p in [start, end):
    #   b = p // HW_PER_BATCH
    #   hw = p % HW_PER_BATCH
    #   x[b, c, hw] for c in 0,1,2
    for p0 in range(start, end, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mask = p < end
        b = p // HW_PER_BATCH
        hw = p % HW_PER_BATCH
        base = b * 3 * HW_PER_BATCH + hw
        x0 = tl.load(X + base + 0 * HW_PER_BATCH, mask=mask, other=0)
        x1 = tl.load(X + base + 1 * HW_PER_BATCH, mask=mask, other=0)
        x2 = tl.load(X + base + 2 * HW_PER_BATCH, mask=mask, other=0)
        t0 = tl.exp(tanh(x0))
        t1 = tl.exp(tanh(x1))
        t2 = tl.exp(tanh(x2))
        s = t0 + t1 + t2
        tl.store(OUT + base + 0 * HW_PER_BATCH, t0 / s, mask=mask)
        tl.store(OUT + base + 1 * HW_PER_BATCH, t1 / s, mask=mask)
        tl.store(OUT + base + 2 * HW_PER_BATCH, t2 / s, mask=mask)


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
