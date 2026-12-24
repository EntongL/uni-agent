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
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n

    # load a tile of x values and keep a local copy for the isin check
    x_tile = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0)
    x_copy = tl.where(mask_n, x_tile, 0.0)

    sq_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    matched = tl.zeros([BLOCK_N], dtype=tl.int1)

    for s in range(0, m, BLOCK_M):
        offs_m = s + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m
        t = tl.load(target_ptr + offs_m, mask=mask_m, other=0.0)

        diff = x_tile[:, None] - t[None, :]
        sq_sum += tl.sum(tl.where(mask_m[None, :], diff * diff, 0.0), axis=1)

        hit = tl.sum((x_copy[:, None] == t[None, :]) & mask_m[None, :], axis=1)
        matched |= (hit > 0)

    tl.store(is_in_ptr + offs_n, matched, mask=mask_n)
    # reduce the per-element squared error to a scalar for this program tile
    tile_loss = tl.sum(sq_sum) / total
    tl.store(loss_ptr + pid, tile_loss)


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
        partial = torch.zeros(nprog, dtype=x.dtype, device=dev)

        grid = (nprog,)
        _isin_mse_kernel[grid](
            x,
            target,
            is_in,
            partial,
            n,
            m,
            float(n),
            BLOCK_N=BLOCK_N,
            BLOCK_M=BLOCK_M,
        )
        loss = partial.sum()
        return is_in, loss
