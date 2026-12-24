import torch
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, out_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    logits = tl.load(logits_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    targets = tl.load(targets_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # BCE With Logits Loss (element-wise):
    # max(z, 0) - z * t + log(1 + exp(-|z|))
    z = logits
    t = targets
    bce_elem = tl.maximum(z, 0.0) - z * t + tl.log(1.0 + tl.exp(-tl.abs(z)))

    # Smooth L1 Loss (element-wise, beta=1.0):
    # where(|x| < 1, 0.5 * x^2 / beta, |x| - 0.5 * beta)
    x = z - t
    ax = tl.abs(x)
    smooth_l1_elem = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    total_sum = tl.sum(total_elem, axis=0)
    total_sum = tl.sum(total_sum, axis=0)

    # Store partial sum; final reduction done outside
    tl.store(out_ptr + pid_m * tl.cdiv(N, BLOCK_N) + pid_n, total_sum)


@triton.jit
def _bce_smooth_l1_fused_kernel(logits_ptr, targets_ptr, out_ptr,
                                total_elements,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    logits = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offs, mask=mask, other=0.0)

    z = logits
    t = targets
    bce_elem = tl.maximum(z, 0.0) - z * t + tl.log(1.0 + tl.exp(-tl.abs(z)))

    x = z - t
    ax = tl.abs(x)
    smooth_l1_elem = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    block_sum = tl.sum(total_elem, axis=0)

    # Atomic add to output scalar
    tl.atomic_add(out_ptr, block_sum)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N
        logits_flat = logits.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)

        out = torch.zeros((), device=logits.device, dtype=logits.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _bce_smooth_l1_fused_kernel[grid](
            logits_flat, targets_flat, out,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if self.reduction == "mean":
            result = out / total_elements
        else:
            result = out

        return result.reshape(())
