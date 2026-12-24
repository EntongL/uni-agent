import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(
    x_ptr, target_ptr, out_ptr, num_elements, split_idx, num_splits,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute smooth L1 loss for one split chunk and store scalar result."""
    # Each program handles one split. Grid: (num_splits,)
    # Load elements in blocks and accumulate sum
    total = tl.zeros((), dtype=tl.float32)
    count = 0
    for off in range(0, num_elements, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < num_elements
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        t_val = tl.load(target_ptr + idx, mask=mask, other=0.0)
        diff = x_val - t_val
        adiff = tl.abs(diff)
        # smooth L1: 0.5 * diff^2 if |diff| < 1, else |diff| - 0.5
        loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
        total += tl.sum(loss)
        count += BLOCK_SIZE
    # Store the mean
    result = total / num_elements
    tl.store(out_ptr + split_idx, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        # x shape: (batch_size, input_size) e.g. (64, 256)
        # split along dim=1 into chunks of split_size
        batch_size, input_size = x.shape
        num_splits = input_size // self.split_size
        elements_per_split = batch_size * self.split_size

        # Generate random targets matching torch.rand_like call sequence
        # Reference calls torch.rand_like(xi) for each split in order
        targets = []
        for i in range(num_splits):
            xi = x[:, i * self.split_size : (i + 1) * self.split_size]
            targets.append(torch.rand_like(xi))

        # Output tensor of shape (num_splits,)
        out = torch.empty(num_splits, dtype=x.dtype, device=x.device)

        # Launch one program per split
        BLOCK_SIZE = 4096
        for i in range(num_splits):
            xi = x[:, i * self.split_size : (i + 1) * self.split_size]
            _smooth_l1_loss_kernel[(1,)](
                xi, targets[i], out, elements_per_split, i, num_splits,
                BLOCK_SIZE=BLOCK_SIZE,
            )

        return out
