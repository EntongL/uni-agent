import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, out_ptr,
                          M, N, inv_total,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    ptrs = offs_m[:, None] * N + offs_n[None, :]
    logits_tile = tl.load(logits_ptr + ptrs, mask=mask_2d, other=0.0)
    targets_tile = tl.load(targets_ptr + ptrs, mask=mask_2d, other=0.0)

    # BCEWithLogitsLoss: max(x,0) - x*z + log(1+exp(-|x|))
    abs_x = tl.abs(logits_tile)
    bce_elem = tl.maximum(logits_tile, 0.0) - logits_tile * targets_tile + tl.log(1.0 + tl.exp(-abs_x))

    # SmoothL1 (beta=1): where(|d|<1, 0.5*d^2, |d|-0.5)
    diff = logits_tile - targets_tile
    ad = tl.abs(diff)
    sl1_elem = tl.where(ad < 1.0, 0.5 * diff * diff, ad - 0.5)

    combined = (bce_elem + sl1_elem) * inv_total
    # Zero out contributions from masked elements
    combined = tl.where(mask_2d, combined, 0.0)

    tile_sum = tl.sum(combined)
    tl.atomic_add(out_ptr, tile_sum)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

    def forward(self, logits, targets):
        L = logits.contiguous()
        T = targets.contiguous()
        M, N = L.shape[0], L.shape[1]
        total = M * N
        inv_total = 1.0 / total

        out = torch.zeros(1, dtype=L.dtype, device=L.device)
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bce_smooth_l1_kernel[grid](L, T, out, M, N, inv_total, BM=BM, BN=BN)
        return out.squeeze()
