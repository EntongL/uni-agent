import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_topk_kernel(
    x_ptr, out_ptr,
    hw, num_classes, k,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid maps to (b, hw_idx): b = pid // hw, hw_idx = pid % hw
    b = pid // hw
    hw_idx = pid % hw

    base = x_ptr + b * num_classes * hw + hw_idx
    offs_c = tl.arange(0, BLOCK_N)
    mask_c = offs_c < num_classes
    vals = tl.load(base + offs_c * hw, mask=mask_c, other=float('-inf'))

    # log_softmax over the num_classes axis
    m = tl.max(vals, 0)
    exp_vals = tl.exp(vals - m)
    s = tl.sum(exp_vals, 0)
    log_s = tl.log(s)
    ls_vals = vals - m - log_s  # shape (BLOCK_N,)

    out_base = out_ptr + b * k * hw + hw_idx

    work = ls_vals
    for r in range(k):
        idx_max = tl.argmax(work, 0)
        val_max = tl.max(work, 0)
        tl.store(out_base + r * hw, val_max)
        work = tl.where(offs_c == idx_max, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        batch_size, num_classes, height, width = x.shape
        hw = height * width
        k = self.k
        out = torch.empty((batch_size, k, height, width), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(num_classes)
        total_rows = batch_size * hw
        _log_softmax_topk_kernel[(total_rows,)](
            x, out, hw, num_classes, k,
            BLOCK_N=BLOCK_N,
        )
        return out
