import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    # x shape: (batch, N, H, W), argsort along dim=1 (N=3)
    # For each (b, h, w), argsort the 3 values x[b, :, h, w]
    # Output: out[b, :, h, w] = argsort indices (int64)
    # Then flatten the result

    pid = tl.program_id(0)
    total_hw = H * W  # 65536
    programs_per_batch = total_hw // BLOCK
    batch_idx = pid // programs_per_batch
    hw_offset = (pid % programs_per_batch) * BLOCK

    # Load 3 values for BLOCK consecutive (h,w) positions
    base_offset = batch_idx * N * H * W + hw_offset + tl.arange(0, BLOCK)
    v0 = tl.load(x_ptr + base_offset + 0 * H * W)
    v1 = tl.load(x_ptr + base_offset + 1 * H * W)
    v2 = tl.load(x_ptr + base_offset + 2 * H * W)

    # Determine argsort of (v0, v1, v2) for each element
    # min_idx = index of minimum value
    min_idx = tl.where(v0 <= v1, tl.where(v0 <= v2, 0, 2), tl.where(v1 <= v2, 1, 2))
    # max_idx = index of maximum value
    max_idx = tl.where(v0 >= v1, tl.where(v0 >= v2, 0, 2), tl.where(v1 >= v2, 1, 2))
    # mid_idx = remaining index
    mid_idx = 3 - min_idx - max_idx

    # Store: out[batch_idx, min_idx, hw] = 0, out[batch_idx, mid_idx, hw] = 1, out[batch_idx, max_idx, hw] = 2
    out_base = batch_idx * N * H * W + hw_offset + tl.arange(0, BLOCK)
    tl.store(out_ptr + out_base + min_idx * H * W, tl.zeros((BLOCK,), dtype=tl.int64))
    tl.store(out_ptr + out_base + mid_idx * H * W, tl.full((BLOCK,), 1, dtype=tl.int64))
    tl.store(out_ptr + out_base + max_idx * H * W, tl.full((BLOCK,), 2, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        batch, N, H, W = x.shape
        out = torch.empty((batch, N, H, W), dtype=torch.int64, device=x.device)

        BLOCK = 1024
        total_hw = H * W
        programs_per_batch = total_hw // BLOCK
        grid = (batch * programs_per_batch,)

        _argsort_dim1_kernel[grid](x, out, N, H, W, BLOCK=BLOCK)

        return out.flatten()
