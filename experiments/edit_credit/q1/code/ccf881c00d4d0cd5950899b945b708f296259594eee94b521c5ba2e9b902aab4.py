import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_argmax_kernel(X_ptr, OUT_ptr,
                               num_classes,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_classes

    x = tl.load(X_ptr + row * num_classes + offs, mask=mask)

    # log_softmax along dim=1
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax_x = x_shifted - tl.log(sum_exp)

    # argmax of log_softmax along dim=1
    # Since log_softmax is monotonic, argmax(log_softmax) == argmax(x)
    # But compute properly: find index of max log_softmax value
    max_val = tl.max(log_softmax_x, axis=0)
    # Create mask where log_softmax_x == max_val, pick first (smallest index)
    is_max = (log_softmax_x == max_val) & mask
    # Use argmax via where + sum trick: multiply index by is_max and sum
    argmax_idx = tl.sum(tl.where(is_max, offs.to(tl.int32), 0), axis=0)

    tl.store(OUT_ptr + row, argmax_idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _log_softmax_argmax_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
