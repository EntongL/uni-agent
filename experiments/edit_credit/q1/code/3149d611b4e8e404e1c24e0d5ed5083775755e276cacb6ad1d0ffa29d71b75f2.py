import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_argmax_kernel(X_ptr, OUT_ptr,
                               num_classes,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_classes
    x = tl.load(X_ptr + row * num_classes + cols, mask=mask)
    # log_softmax along dim=1
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax_x = x_shifted - tl.log(sum_exp)
    # argmax along dim=1
    argmax_idx = tl.argmax(log_softmax_x, axis=0)
    tl.store(OUT_ptr + row, argmax_idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _log_softmax_argmax_kernel[(batch_size,)](
            x, out, num_classes,
            BLOCK_SIZE=BLOCK_SIZE
        )
        return out
