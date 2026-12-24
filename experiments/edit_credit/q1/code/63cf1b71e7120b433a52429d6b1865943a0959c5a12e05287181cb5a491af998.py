import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_sl1_mean_fused(logits_ptr, targets_ptr, out_ptr,
                        M, N, inv_total,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    l_ptrs = logits_ptr + offs_m[:, None] * N + offs_n[None, :]
    t_ptrs = targets_ptr + offs_m[:, None] * N + offs_n[None, :]

    z = tl.load(l_ptrs, mask=mask2d, other=0.0)
    t = tl.load(t_ptrs, mask=mask2d, other=0.0)

    # BCEWithLogitsLoss: max(z,0) - z*t + log(1+exp(-|z|))
    abs_z = tl.abs(z)
    bce = tl.maximum(z, 0.0) - z * t + tl.log(1.0 + tl.exp(-abs_z))

    # SmoothL1 (beta=1): where(|d|<1, 0.5*d^2, |d|-0.5)
    d = z - t
    ad = tl.abs(d)
    sl1 = tl.where(ad < 1.0, 0.5 * d * d, ad - 0.5)

    elem = bce + sl1
    # Scale by 1/total_elements so atomic_add accumulates the mean directly
    scaled_sum = tl.sum(tl.where(mask2d, elem, 0.0)) * inv_total
    tl.atomic_add(out_ptr, scaled_sum)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N
        inv_total = 1.0 / total_elements

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

        out = torch.zeros((), device=logits.device, dtype=logits.dtype)
        _bce_sl1_mean_fused[(grid)](
            logits, targets, out, M, N, inv_total,
            BM=BM, BN=BN
        )
        return out
