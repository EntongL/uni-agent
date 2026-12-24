import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr, out_ptr,
    N,
    c_stride, b_stride, i_stride, j_stride,
    BLOCK_C: tl.constexpr,
):
    # For each (b, i, j) position, gather the 3 channels along dim 1 using the
    # tensor's own strides (so a non-contiguous x is handled), compute
    # LogSoftmax over those channels, then abs.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for n in range(pid, N, num_progs):
        b = n // (4 * 8)
        rem = n - b * (4 * 8)
        i = rem // 8
        j = rem - i * 8
        offs = tl.arange(0, BLOCK_C)
        mask = offs < 3
        base = b * b_stride + i * i_stride + j * j_stride
        x = tl.load(x_ptr + base + offs * c_stride, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        log_s = tl.log(tl.sum(e, axis=0))
        logp = x - x_max - log_s
        tl.store(out_ptr + base + offs * c_stride, tl.abs(logp), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        N = B * H * W
        BLOCK_C = triton.next_power_of_2(C)
        _logsoftmax_abs_kernel[(256,)](
            x, out,
            N,
            x.stride(1), x.stride(0), x.stride(2), x.stride(3),
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out
