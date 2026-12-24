import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_argmax_kernel(X_PTR, OUT_PTR,
                                num_classes,
                                BLOCK_NC: tl.constexpr):
    row = tl.program_id(0)
    offs_nc = tl.arange(0, BLOCK_NC)
    mask = offs_nc < num_classes

    x = tl.load(X_PTR + row * num_classes + offs_nc, mask=mask)

    # log_softmax along dim=1
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum_exp = tl.sum(x_exp, axis=0)
    log_softmax_x = x_shifted - tl.log(x_sum_exp)

    # argmax along dim=1
    argmax_idx = tl.argmax(log_softmax_x, axis=0)

    tl.store(OUT_PTR + row, argmax_idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_NC = triton.next_power_of_2(num_classes)
        _log_softmax_argmax_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_NC=BLOCK_NC,
        )
        return out
