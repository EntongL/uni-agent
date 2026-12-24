import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(
    x_ptr, target_ptr, out_ptr, num_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute smooth L1 loss (mean reduction) for one tensor."""
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, num_elements, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < num_elements
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        t_val = tl.load(target_ptr + idx, mask=mask, other=0.0)
        diff = x_val - t_val
        adiff = tl.abs(diff)
        loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
        total += tl.sum(loss)
    result = total / num_elements
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        # Exactly mirror reference operation sequence for RNG compatibility
        x_splits = torch.split(x, self.split_size, dim=1)
        targets = [torch.rand_like(xi) for xi in x_splits]

        num_splits = len(x_splits)
        out = torch.empty(num_splits, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 4096
        for i in range(num_splits):
            xi_flat = x_splits[i].reshape(-1)
            ti_flat = targets[i].reshape(-1)
            n = xi_flat.numel()
            _smooth_l1_loss_kernel[(1,)](
                xi_flat, ti_flat, out[i:i+1], n,
                BLOCK_SIZE=BLOCK_SIZE,
            )

        return out
