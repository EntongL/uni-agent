import torch
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, result_ptr,
                          M, N, total_elements,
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

    tile_sum = tl.sum(combined)
    tl.atomic_add(result_ptr, tile_sum / total_elements)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N

        result = torch.zeros((), device=logits.device, dtype=logits.dtype)

        BLOCK_M = 128
        BLOCK_N = 16

        grid_m = triton.cdiv(M, BLOCK_M)
        grid_n = triton.cdiv(N, BLOCK_N)

        _bce_smooth_l1_kernel[(grid_m, grid_n)](
            logits, targets, result, M, N, total_elements,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )

        return result
