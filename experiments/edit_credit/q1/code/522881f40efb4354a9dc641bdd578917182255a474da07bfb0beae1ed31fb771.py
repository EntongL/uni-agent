import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_stats_kernel(
    x_ptr, stats_ptr,
    total_elements,
    NUM_CHUNKS: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    # Compute sum and sum_sq for each channel
    # x shape: [N, 3, H, W]
    # stats_ptr: [3, 2] where stats[c, 0] = sum, stats[c, 1] = sum_sq
    c = tl.program_id(0)
    chunk = tl.program_id(1)

    chunk_size = (total_elements + NUM_CHUNKS - 1) // NUM_CHUNKS
    start = chunk * chunk_size
    end = start + chunk_size
    if end > total_elements:
        end = total_elements

    sum_val = 0.0
    sum_sq_val = 0.0

    for i in range(start, end, TILE_SIZE):
        offs = tl.arange(0, TILE_SIZE)
        mask = (i + offs) < end
        vals = tl.load(x_ptr + c * total_elements + i + offs, mask=mask, other=0.0)
        sum_val += tl.sum(vals)
        sum_sq_val += tl.sum(vals * vals)

    # Store partial sums
    tl.atomic_add(stats_ptr + c * 2, sum_val)
    tl.atomic_add(stats_ptr + c * 2 + 1, sum_sq_val)


@triton.jit
def _prod_kernel(
    x_ptr, gamma_ptr, beta_ptr, stats_ptr, out_ptr,
    total_rows, eps,
    N, H, W,
    W_CONST: tl.constexpr,
):
    # x shape: [N, 3, H, W]
    # out shape: [N, 1, H, W]
    # stats_ptr: [3, 2] where stats[c, 0] = sum, stats[c, 1] = sum_sq
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total_elements = N * H * W

    for row in range(pid, total_rows, num_progs):
        b = row // H
        h = row % H
        w_off = tl.arange(0, W_CONST)

        # Channel 0
        c0_val = tl.load(x_ptr + b * 3 * H * W + 0 * H * W + h * W + w_off)
        sum0 = tl.load(stats_ptr + 0)
        sum_sq0 = tl.load(stats_ptr + 1)
        mean0 = sum0 / total_elements
        var0 = (sum_sq0 - sum0 * sum0 / total_elements) / (total_elements - 1)
        g0 = tl.load(gamma_ptr + 0)
        b0 = tl.load(beta_ptr + 0)
        norm0 = (c0_val - mean0) * tl.math.rsqrt(var0 + eps) * g0 + b0

        # Channel 1
        c1_val = tl.load(x_ptr + b * 3 * H * W + 1 * H * W + h * W + w_off)
        sum1 = tl.load(stats_ptr + 2)
        sum_sq1 = tl.load(stats_ptr + 3)
        mean1 = sum1 / total_elements
        var1 = (sum_sq1 - sum1 * sum1 / total_elements) / (total_elements - 1)
        g1 = tl.load(gamma_ptr + 1)
        b1 = tl.load(beta_ptr + 1)
        norm1 = (c1_val - mean1) * tl.math.rsqrt(var1 + eps) * g1 + b1

        # Channel 2
        c2_val = tl.load(x_ptr + b * 3 * H * W + 2 * H * W + h * W + w_off)
        sum2 = tl.load(stats_ptr + 4)
        sum_sq2 = tl.load(stats_ptr + 5)
        mean2 = sum2 / total_elements
        var2 = (sum_sq2 - sum2 * sum2 / total_elements) / (total_elements - 1)
        g2 = tl.load(gamma_ptr + 2)
        b2 = tl.load(beta_ptr + 2)
        norm2 = (c2_val - mean2) * tl.math.rsqrt(var2 + eps) * g2 + b2

        result = norm0 * norm1 * norm2
        tl.store(out_ptr + b * H * W + h * W + w_off, result)


class ModelNew(nn.Module):
    def __init__(self, num_features=3, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, C, H, W = x.shape
        out = torch.empty(batch_size, 1, H, W, device=x.device, dtype=x.dtype)
        eps = self.batchnorm2d.eps

        if self.batchnorm2d.affine:
            gamma = self.batchnorm2d.weight
            beta = self.batchnorm2d.bias
        else:
            gamma = torch.ones(C, device=x.device, dtype=x.dtype)
            beta = torch.zeros(C, device=x.device, dtype=x.dtype)

        # Allocate buffer for stats: [3, 2] = [sum, sum_sq] per channel
        stats = torch.zeros(6, device=x.device, dtype=torch.float32)

        # Compute stats in Triton
        NUM_CHUNKS = 256
        total_elements = batch_size * H * W
        stats_grid = (C, NUM_CHUNKS)
        _compute_stats_kernel[stats_grid](
            x, stats, total_elements,
            NUM_CHUNKS=NUM_CHUNKS,
            TILE_SIZE=8192,
        )

        # Compute the normalized product
        total_rows = batch_size * H
        grid = (256,)
        _prod_kernel[grid](
            x, gamma, beta, stats, out,
            total_rows, eps,
            batch_size, H, W,
            W_CONST=W,
        )
        return out
