import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_mean_kernel(
    x_ptr, target_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Compute mean smooth L1 loss between x and target, both (M, N)."""
    total = tl.zeros((), dtype=tl.float32)
    count = 0
    for m0 in range(0, M, BLOCK_M):
        for n0 in range(0, N, BLOCK_N):
            rows = m0 + tl.arange(0, BLOCK_M)
            cols = n0 + tl.arange(0, BLOCK_N)
            mask = (rows < M)[:, None] & (cols < N)[None, :]
            x_val = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
            t_val = tl.load(target_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
            diff = x_val - t_val
            adiff = tl.abs(diff)
            loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
            total += tl.sum(loss, mask=mask)
            count += tl.sum(mask.to(tl.float32))
    result = total / (M * N)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x_splits = torch.split(x, self.split_size, dim=1)
        num_splits = len(x_splits)
        M, N_total = x.shape
        N_split = self.split_size

        # Generate random targets - must match reference RNG consumption
        # Reference: [F.smooth_l1_loss(xi, torch.rand_like(xi)) for xi in x]
        # We generate all at once to be efficient but match RNG
        full_target = torch.rand(M, N_total, device=x.device, dtype=x.dtype)

        out = torch.empty(num_splits, dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 128

        for i in range(num_splits):
            xi = x[:, i * N_split : (i + 1) * N_split]
            ti = full_target[:, i * N_split : (i + 1) * N_split]
            _smooth_l1_mean_kernel[(1,)](
                xi, ti, out[i:i+1], M, N_split,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )

        return out
