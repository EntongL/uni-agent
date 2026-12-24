import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, batch, BLOCK: tl.constexpr):
    # x shape: (16, 3, 256, 256), argsort along dim=1 (size 3)
    # Each program handles a chunk of batch elements
    # Total batch: 16

    H = 256
    W = 256
    HW = H * W  # 65536

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Loop over batch elements
    for b in range(pid, batch, num_progs):
        # Process all HW positions for this batch element
        for hw_block in range(0, HW, BLOCK):
            hw_idx = hw_block + tl.arange(0, BLOCK)
            mask = hw_idx < HW

            # Load 3 values along dim=1
            base = b * 3 * HW + hw_idx
            v0 = tl.load(x_ptr + base + 0 * HW, mask=mask, other=0)
            v1 = tl.load(x_ptr + base + 1 * HW, mask=mask, other=0)
            v2 = tl.load(x_ptr + base + 2 * HW, mask=mask, other=0)

            # Compute ranks for stable argsort
            r0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
            r1 = tl.where(v0 < v1, 1, 0) + tl.where(v2 < v1, 1, 0) + tl.where((v0 == v1) & (0 < 1), 1, 0)
            r2 = tl.where(v0 < v2, 1, 0) + tl.where(v1 < v2, 1, 0) + tl.where((v0 == v2) & (0 < 2), 1, 0) + tl.where((v1 == v2) & (1 < 2), 1, 0)

            # argsort result: index i such that rank[i] == k
            idx0 = tl.where(r0 == 0, 0, tl.where(r1 == 0, 1, 2))
            idx1 = tl.where(r0 == 1, 0, tl.where(r1 == 1, 1, 2))
            idx2 = tl.where(r0 == 2, 0, tl.where(r1 == 2, 1, 2))

            # Store to output as int64
            tl.store(out_ptr + base + 0 * HW, idx0.to(tl.int64), mask=mask)
            tl.store(out_ptr + base + 1 * HW, idx1.to(tl.int64), mask=mask)
            tl.store(out_ptr + base + 2 * HW, idx2.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        batch = x.shape[0]
        grid = (batch,)
        _argsort_dim1_kernel[grid](x, out, batch, BLOCK=256)
        return out.flatten()
