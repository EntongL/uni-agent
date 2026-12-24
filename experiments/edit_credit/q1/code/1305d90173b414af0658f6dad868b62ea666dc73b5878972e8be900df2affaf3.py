import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         S, M, total_rows,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for row_id in tl.range(pid, total_rows, step):
        M2 = row_id % M
        M1 = (row_id // M) % M
        M0 = row_id // (M * M)
        base = x_ptr + (M0 * S + M1) * M + M2
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < S
        x = tl.load(base + offs, mask=mask, other=float('-inf'))
        y = tl.math.tanh(x)
        m = tl.max(y, axis=0)
        e = tl.exp(y - m)
        s = tl.sum(e, axis=0)
        res = e / s
        out_base = out_ptr + (M0 * S + M1) * M + M2
        tl.store(out_base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        S = x.shape[1]
        M = x.shape[2] * x.shape[3]
        total_rows = x.shape[0] * S * M
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(S)
        _tanh_softmax_kernel[(256,)](
            x, out, S, M, total_rows, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
