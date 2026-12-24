import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    is_in_ptr,
    loss_ptr,
    n,
    m,
    total,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)

    # Each program owns a contiguous tile of rows for the isin output.
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n

    x_tile = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0)
    x_copy = tl.where(mask_n, x_tile, 0.0)

    # Kahan-compensated float32 accumulation for the per-row squared sums.
    sq_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    comp = tl.zeros([BLOCK_N], dtype=tl.float32)
    matched = tl.zeros([BLOCK_N], dtype=tl.int1)

    for s in range(0, m, BLOCK_M):
        offs_m = s + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m
        t = tl.load(target_ptr + offs_m, mask=mask_m, other=0.0)

        diff = x_tile[:, None] - t[None, :]
        partial = tl.sum(tl.where(mask_m[None, :], diff * diff, 0.0), axis=1)

        y = partial - comp
        tsum = sq_sum + y
        comp = (tsum - sq_sum) - y
        sq_sum = tsum

        hit = tl.sum((x_copy[:, None] == t[None, :]) & mask_m[None, :], axis=1)
        matched |= (hit > 0)

    tl.store(is_in_ptr + offs_n, matched, mask=mask_n)

    # F.mse_loss broadcasts target to x and divides by x.numel() (n).
    # Accumulate the global MSE sum across programs with atomics in float32.
    tile_sum = tl.sum(sq_sum)
    tl.atomic_add(loss_ptr, tile_sum)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        dev = x.device
        n = x.numel()
        m = target.numel()

        is_in = torch.empty(n, dtype=torch.bool, device=dev)
        BLOCK_N = 128
        BLOCK_M = 64
        nprog = triton.cdiv(n, BLOCK_N)

        loss_acc = torch.zeros(1, dtype=x.dtype, device=dev)

        grid = (nprog,)
        _isin_mse_kernel[grid](
            x,
            target,
            is_in,
            loss_acc,
            n,
            m,
            float(n),
            BLOCK_N=BLOCK_N,
            BLOCK_M=BLOCK_M,
        )
        loss = loss_acc[0] / n
        return is_in, loss
