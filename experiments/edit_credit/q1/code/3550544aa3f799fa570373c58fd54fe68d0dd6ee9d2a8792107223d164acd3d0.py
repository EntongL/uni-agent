import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    X, OUT,
    batch_size, num_classes, hw,
    k: tl.constexpr,
    BLOCK_NC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    nc_offsets = tl.arange(0, BLOCK_NC)
    mask_nc = nc_offsets < num_classes

    # X layout: (batch_size, num_classes, hw)
    x_ptrs = X + pid_b * (num_classes * hw) + nc_offsets * hw + pid_hw
    x_vals = tl.load(x_ptrs, mask=mask_nc, other=float('-inf'))

    # log_softmax over num_classes dim
    x_max = tl.max(x_vals, 0)
    x_shifted = x_vals - x_max
    x_exp = tl.exp(x_shifted)
    x_exp = tl.where(x_vals == float('-inf'), 0.0, x_exp)
    x_sum = tl.sum(x_exp, 0)
    log_softmax_vals = x_shifted - tl.log(x_sum)
    log_softmax_vals = tl.where(mask_nc, log_softmax_vals, float('-inf'))

    # Top-k: iteratively find max, store, mask out
    work = log_softmax_vals

    for ki in tl.static_range(k):
        cur_max = tl.max(work, 0)
        out_ptrs = OUT + pid_b * (k * hw) + ki * hw + pid_hw
        tl.store(out_ptrs, cur_max)
        max_idx = tl.argmax(work, 0)
        mask_this = (nc_offsets == max_idx)
        work = tl.where(mask_this, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        batch_size, num_classes, height, width = x.shape
        hw = height * width
        k = self.k

        x_3d = x.reshape(batch_size, num_classes, hw)
        out = torch.empty((batch_size, k, height, width), device=x.device, dtype=x.dtype)
        out_3d = out.reshape(batch_size, k, hw)

        BLOCK_NC = triton.next_power_of_2(num_classes)

        grid = (batch_size, hw)
        _logsoftmax_topk_kernel[grid](
            x_3d, out_3d,
            batch_size, num_classes, hw,
            k=k,
            BLOCK_NC=BLOCK_NC,
        )

        return out
