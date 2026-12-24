import torch
import triton
import triton.language as tl


@triton.jit
def _init_zero_kernel(ptr):
    tl.store(ptr, tl.zeros((), dtype=ptr.dtype.element_ty))


@triton.jit
def _bce_smooth_l1_fused_kernel(logits_ptr, targets_ptr, out_ptr,
                                M, N, inv_total,
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptrs = offs_m[:, None] * N + offs_n[None, :]
    logits = tl.load(logits_ptr + ptrs, mask=mask2d, other=0.0)
    targets = tl.load(targets_ptr + ptrs, mask=mask2d, other=0.0)

    # BCEWithLogitsLoss elementwise: max(x,0) - x*z + log(1+exp(-|x|))
    abs_x = tl.abs(logits)
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))

    # SmoothL1Loss elementwise (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    l1_elem = tl.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)

    combined = bce_elem + l1_elem
    combined = tl.where(mask2d, combined, 0.0)

    tile_sum = tl.sum(combined) * inv_total
    tl.atomic_add(out_ptr, tile_sum)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N
        inv_total = 1.0 / total_elements

        # Allocate and zero-init output buffer via Triton
        out = logits.new_empty(1)
        _init_zero_kernel[(1,)](out)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bce_smooth_l1_fused_kernel[grid](logits, targets, out, M, N, inv_total,
                                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # out[0] holds the final scalar result (mean of bce + smooth_l1)
        return out[0]
