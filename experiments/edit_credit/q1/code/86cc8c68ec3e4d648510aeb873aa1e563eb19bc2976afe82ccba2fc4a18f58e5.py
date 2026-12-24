import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(
    X, G, B, OUT,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Per-channel batch statistics (batch-mode BN). Each program owns a full
    # chunk of HW (CHUNK rows) for every channel, so axis-0 sums give each
    # channel's batch total over all N*CHUNK rows.
    p = tl.program_id(0)
    CHUNK: tl.constexpr = HW // BLOCK
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    offs_r = p * CHUNK + tl.arange(0, CHUNK)
    tile = tl.load(X + offs_c[None, :] * HW + offs_r[:, None], mask=mask_c[None, :], other=0.0)
    ssum = tl.sum(tile, axis=0)
    ssumsq = tl.sum(tile * tile, axis=0)
    inv = 1.0 / (N * CHUNK)
    mean = ssum * inv
    var = tl.maximum(ssumsq * inv - mean * mean, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + offs_c, mask=mask_c, other=0.0)
    b = tl.load(B + offs_c, mask=mask_c, other=0.0)

    # Per (n, hw) output row: BatchNorm2d then product over the C channels.
    offs_hw = p * BLOCK + tl.arange(0, BLOCK)
    mask_hw = offs_hw < HW
    n = p // BLOCK
    r = offs_hw % HW
    base = n * C * HW + offs_c[None, :] * HW + r[:, None]
    mask = mask_hw[:, None] & mask_c[None, :]
    xv = tl.load(X + base, mask=mask, other=0.0)
    yv = (xv - mean[None, :]) * rstd[None, :] * g[None, :] + b[None, :]
    yv = tl.where(mask, yv, 1.0)
    prod = tl.prod(yv, axis=1)
    tl.store(OUT + offs_hw, prod, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, Wd = x.shape
        HW = H * Wd
        bn = self.batchnorm2d
        if bn.affine:
            gamma = bn.weight
            beta = bn.bias
        else:
            gamma = torch.ones(C, device=x.device, dtype=x.dtype)
            beta = torch.zeros(C, device=x.device, dtype=x.dtype)
        out = torch.empty((N, 1, H, Wd), device=x.device, dtype=x.dtype)

        BLOCK = 256
        grid = (HW // BLOCK,)
        _bn2d_prod_kernel[grid](
            x, gamma, beta, out,
            N, C, HW, bn.eps,
            BLOCK=BLOCK,
            BLOCK_C=max(1, triton.next_power_of_2(C)),
        )
        return out
