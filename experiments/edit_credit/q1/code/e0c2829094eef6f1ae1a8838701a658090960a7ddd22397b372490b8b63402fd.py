import torch
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_argmax_kernel(X_ptr, OUT_ptr,
                              num_classes,
                              BLOCK_NC: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_NC)
    mask = offs < num_classes
    x = tl.load(X_ptr + row * num_classes + offs, mask=mask)

    # log_softmax over dim=1 (faithful to reference), then argmax.
    # log_softmax is monotonic per-row so argmax(log_softmax(x)) == argmax(x),
    # but compute log_softmax explicitly to mirror the operator.
    x_max = tl.max(x, axis=0)
    # numerically stable log_softmax
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax = tl.log(exp_x) - tl.log(sum_exp)

    # argmax over the row
    idx = tl.argmax(log_softmax, axis=0)
    tl.store(OUT_ptr + row, idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_NC = triton.next_power_of_2(num_classes)
        _logsoftmax_argmax_kernel[(batch_size,)](
            x, out, num_classes,
            BLOCK_NC=BLOCK_NC,
        )
        return out
