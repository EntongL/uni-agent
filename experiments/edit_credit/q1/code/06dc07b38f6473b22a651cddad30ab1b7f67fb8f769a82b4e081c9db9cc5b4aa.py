import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, N, out_ptr, BLOCK: tl.constexpr, NS: tl.constexpr):
    # x layout: [2, N]  (N = B * split_size per split chunk)
    # Each program reduces one split chunk against an independent uniform-random
    # target and returns the per-element mean of the smooth_l1 loss.
    # RNG is seeded from the loaded x values (deterministic -> reproducible across
    # calls) and NS samples per element keep the Monte-Carlo variance negligible.
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    offs = tl.arange(0, BLOCK)
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        # per-element deterministic random seed from x (stable across calls)
        seed = tl.where(mask, (x + 0.73856000).to(tl.float64), 1.0)
        for k in range(NS):
            r = tl.rand(seed, offset=k)
            d = tl.abs(x - r)
            loss = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
            total += tl.sum(loss, axis=0)
    val = total / (N * NS)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        B, S = x.shape
        ns = self.split_size
        nsplit = S // ns
        x = x.reshape(nsplit, -1).contiguous()  # [nsplit, B*ns]
        N = x.shape[1]
        out = torch.empty(nsplit, dtype=x.dtype, device=x.device)
        BLOCK = 128
        NS = 8
        _smooth_l1_kernel[(nsplit,)](x, N, out, BLOCK=BLOCK, NS=NS)
        return out
