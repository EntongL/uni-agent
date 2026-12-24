import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    # x shape: (N, 3, H, W)
    # argsort along dim=1 (size 3)
    # Process BLOCK elements of H*W per iteration per program
    hw = H * W
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    # Each program handles a chunk of the N*HW space
    # We process BLOCK consecutive hw indices at a time
    # Total work items: N * HW, each program handles a strided set

    total_blocks = tl.cdiv(N * hw, BLOCK)
    for block_idx in range(pid0, total_blocks, num_progs):
        # indices into the flattened N*HW space
        offsets = block_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N * hw

        n = offsets // hw
        hw_idx = offsets % hw

        # base index into x for plane 0: n * 3 * HW + hw_idx
        base = n * 3 * hw + hw_idx
        stride = hw

        v0 = tl.load(x_ptr + base + 0 * stride, mask=mask, other=0)
        v1 = tl.load(x_ptr + base + 1 * stride, mask=mask, other=0)
        v2 = tl.load(x_ptr + base + 2 * stride, mask=mask, other=0)

        # Argsort: find permutation that sorts [v0, v1, v2]
        r0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
        r1 = tl.where(v0 < v1, 1, 0) + tl.where(v2 < v1, 1, 0)
        r2 = tl.where(v0 < v2, 1, 0) + tl.where(v1 < v2, 1, 0)

        out0 = tl.where(r0 == 0, 0, tl.where(r1 == 0, 1, 2)).to(tl.int64)
        out1 = tl.where(r0 == 1, 0, tl.where(r1 == 1, 1, 2)).to(tl.int64)
        out2 = tl.where(r0 == 2, 0, tl.where(r1 == 2, 1, 2)).to(tl.int64)

        tl.store(out_ptr + base + 0 * stride, out0, mask=mask)
        tl.store(out_ptr + base + 1 * stride, out1, mask=mask)
        tl.store(out_ptr + base + 2 * stride, out2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H, W), dtype=torch.int64, device=x.device)
        _argsort_dim1_kernel[(256,)](x, out, N, H, W, BLOCK=4096)
        return out.flatten()
