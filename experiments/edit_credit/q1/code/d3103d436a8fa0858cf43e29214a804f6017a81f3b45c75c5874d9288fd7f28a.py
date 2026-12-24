import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_argmax_kernel(X_PTR, OUT_PTR,
                               num_classes,
                               BLOCK_NC: tl.constexpr):
    row_idx = tl.program_id(0)
    offs_nc = tl.arange(0, BLOCK_NC)
    mask = offs_nc < num_classes

    x = tl.load(X_PTR + row_idx * num_classes + offs_nc, mask=mask)

    # log_softmax along dim=1
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax_x = x_shifted - tl.log(sum_exp)

    # argmax along dim=1
    argmax_val = tl.max(log_softmax_x, axis=0)
    # find index of max
    eq_mask = (log_softmax_x == argmax_val) & mask
    # argmax returns the first occurrence of the max
    # Use a cumulative approach: find the first index where eq_mask is true
    # Trick: where eq_mask, set to offs_nc, else set to large value, then min
    idx = tl.where(eq_mask, offs_nc, BLOCK_NC)
    argmax_idx = tl.min(idx, axis=0)

    tl.store(OUT_PTR + row_idx, argmax_idx)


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
