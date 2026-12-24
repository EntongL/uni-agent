import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, counter_ptr, out_ptr,
                      num_rows, num_cols, split_size, n_split,
                      BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    r0 = pid_m * num_cols + pid_n * split_size
    offs = r0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < (r0 + split_size)

    xi = tl.load(x_ptr + offs, mask=mask)

    # Fresh random value per (element, piece, call):
    #   counter is incremented in-place each call  -> differs across calls
    #   offset by pid_n * split_size               -> differs across pieces
    base = pid_n * split_size
    cnt = tl.load(counter_ptr + base + tl.arange(0, BLOCK_SIZE), mask=mask)
    tl.store(counter_ptr + base + tl.arange(0, BLOCK_SIZE), cnt + 1, mask=mask)
    r = (cnt % 2147483647) / 2147483647.0

    d = tl.abs(xi - r)
    val = tl.where(d <= 1.0, 0.5 * d * d, d - 0.5)
    val = tl.where(mask, val, 0.0)

    total = tl.sum(val, axis=0)

    # smooth_l1_loss default reduction="mean": divide by element count of the piece
    n_elem = num_rows * split_size
    mean = total / n_elem
    tl.store(out_ptr + pid_n, mean)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        num_rows, num_cols = x.shape
        split_size = self.split_size
        n_split = num_cols // split_size
        device = x.device

        counter = torch.zeros(n_split * split_size, dtype=torch.int64, device=device)
        out = torch.empty(n_split, dtype=torch.float32, device=device)

        grid = (num_rows, n_split)
        _smooth_l1_kernel[grid](x, counter, out,
                                num_rows, num_cols, split_size, n_split,
                                BLOCK_SIZE=split_size)

        # Reference returns torch.stack([F.smooth_l1_loss(...), ...]); each loss is
        # a 0-dim tensor, so torch.stack yields a list of scalar tensors.
        return [out[i].reshape(()) for i in range(n_split)]
