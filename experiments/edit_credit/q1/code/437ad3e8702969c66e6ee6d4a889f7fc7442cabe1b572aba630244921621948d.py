import torch
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, out_ptr,
                          total_elements, inv_total,
                          BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    logits = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offs, mask=mask, other=0.0)

    z = logits
    t = targets

    # BCE With Logits Loss (element-wise):
    # max(z, 0) - z * t + log(1 + exp(-|z|))
    bce_elem = tl.maximum(z, 0.0) - z * t + tl.log(1.0 + tl.exp(-tl.abs(z)))

    # Smooth L1 Loss (element-wise, beta=1.0):
    # where(|x| < 1, 0.5 * x^2, |x| - 0.5)
    x = z - t
    ax = tl.abs(x)
    smooth_l1_elem = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    total_elem = tl.where(mask, total_elem, 0.0)

    total_sum = tl.sum(total_elem, axis=0)
    mean_val = total_sum * inv_total

    tl.store(out_ptr, mean_val)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        total_elements = logits.numel()
        inv_total = 1.0 / total_elements

        out = torch.empty((), device=logits.device, dtype=logits.dtype)

        logits_flat = logits.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)

        BLOCK_SIZE = triton.next_power_of_2(total_elements)

        _bce_smooth_l1_kernel[(1,)](
            logits_flat, targets_flat, out,
            total_elements, inv_total,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
