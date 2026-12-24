import torch
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_argmax_kernel(x_ptr, out_ptr,
                              num_classes,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_classes

    x = tl.load(x_ptr + row * num_classes + cols, mask=mask, other=float('-inf'))

    # Compute log_softmax along the row
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax_x = x - (x_max + tl.log(sum_exp))

    # Argmax: find first index of maximum value
    max_val = tl.max(log_softmax_x, axis=0)
    is_max = (log_softmax_x == max_val) & mask
    argmax_idx = tl.min(tl.where(is_max, cols, BLOCK_SIZE), axis=0)

    tl.store(out_ptr + row, argmax_idx.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _logsoftmax_argmax_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
