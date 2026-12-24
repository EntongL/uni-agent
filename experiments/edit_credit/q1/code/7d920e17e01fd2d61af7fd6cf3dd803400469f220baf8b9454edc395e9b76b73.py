import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    batch_size, input_dim, height, width, threshold_value,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    total = height * width
    hw = height * width

    d_idx = tl.arange(0, 4)
    d_mask = d_idx < input_dim
    b_idx = tl.arange(0, BLOCK)
    b_mask = b_idx < batch_size

    for pid in range(pid0, total, num_progs):
        w = pid % width
        h = pid // width

        offsets = b_idx[:, None] * input_dim * hw + d_idx[None, :] * hw + h * width + w
        mask2d = b_mask[:, None] & d_mask[None, :]
        vals = tl.load(x_ptr + offsets, mask=mask2d, other=float('-inf'))

        per_d = tl.where(vals > threshold_value, 1, 0)
        all_ok = tl.min(per_d, axis=0)

        candidate = tl.where(all_ok == 1, d_idx, 9999)
        result = tl.min(candidate, axis=0)
        result = tl.where(result == 9999, -1, result)

        tl.store(out_ptr + pid, result.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.input_dim = input_dim
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch_size = x.shape[0]
        input_dim = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (256,)
        _all_argmax_kernel[grid](
            x, out,
            batch_size, input_dim, height, width, self.threshold_value,
            BLOCK=32,
        )
        return out
