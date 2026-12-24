import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_argmax_onehot_kernel(
    X_ptr, OUT_ptr,
    num_classes,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_classes

    x = tl.load(X_ptr + row * num_classes + cols, mask=mask, other=float('-inf'))

    # Find argmax (softmax is monotonic so argmax(softmax(x)) == argmax(x))
    max_val = tl.max(x, axis=0)

    # Create one-hot for first occurrence of max (matches torch.argmax behavior)
    is_max = (x == max_val) & mask
    cum = tl.cumsum(is_max.to(tl.int32), axis=0)
    first_max = is_max & (cum == 1)

    # Store one-hot as int64
    out_vals = tl.where(first_max, 1, 0)
    tl.store(OUT_ptr + row * num_classes + cols, out_vals.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        out = torch.empty((batch_size, num_classes), dtype=torch.int64, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(num_classes)

        _softmax_argmax_onehot_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
