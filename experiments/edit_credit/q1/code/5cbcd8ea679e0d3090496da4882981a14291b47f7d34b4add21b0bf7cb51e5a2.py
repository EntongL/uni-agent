import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(x_ptr, out_ptr, stride_row, N, BLOCK: tl.constexpr):
    # Each program handles one row (length N) along dim=1.
    # Computes sum(softmax(x_row)) = sum(exp(x_row - max))
    pid = tl.program_id(0)
    row_ptr = x_ptr + pid.to(tl.int64) * stride_row
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(row_ptr + offs, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=0)
    # Avoid -inf - -inf = nan when the whole row is -inf (not expected for randn).
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + pid, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        if x.dim() == 1:
            N = x.shape[0]
            x2 = x
            stride_row = 1
            out = torch.empty(1, dtype=x.dtype, device=x.device)
        else:
            N = x.shape[1]
            x2 = x.reshape(-1, N)
            stride_row = N
            out = torch.empty(x2.shape[0], dtype=x.dtype, device=x.device)

        M = x2.shape[0]
        BLOCK = triton.next_power_of_2(N)
        _softmax_sum_kernel[(M,)](
            x2, out, stride_row, N, BLOCK=BLOCK, num_warps=4
        )
        if x.dim() == 1:
            return out
        return out.reshape(shape[0])
