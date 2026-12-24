import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(x_ptr, out_ptr, stride_row, M, N,
                        BLOCK: tl.constexpr, NCHUNK: tl.constexpr):
    # Fixed grid of programs; each loops over rows with tl.num_programs(0).
    # Computes sum(softmax(x_row)) = sum(exp(x_row - max)) per row.
    # Accumulates the row sum in NCHUNK scalar chunks to reduce float32
    # accumulation error vs torch's ~1.0.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, M, nprog):
        row_ptr = x_ptr + r.to(tl.int64) * stride_row
        m = float("-inf")
        for c in tl.static_range(0, BLOCK, NCHUNK):
            co = c + tl.arange(0, NCHUNK)
            x = tl.load(row_ptr + co, mask=co < N, other=float("-inf"))
            m = tl.maximum(m, tl.max(x, axis=0))
        s = 0.0
        for c in tl.static_range(0, BLOCK, NCHUNK):
            co = c + tl.arange(0, NCHUNK)
            x = tl.load(row_ptr + co, mask=co < N, other=float("-inf"))
            e = tl.exp(x - m)
            e = tl.where(co < N, e, 0.0)
            s += tl.sum(e, axis=0)
        tl.store(out_ptr + r, s)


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
            M = 1
        else:
            N = x.shape[1]
            x2 = x.reshape(-1, N)
            stride_row = N
            out = torch.empty(x2.shape[0], dtype=x.dtype, device=x.device)
            M = x2.shape[0]

        BLOCK = triton.next_power_of_2(N)
        NCHUNK = 8
        grid = (256,)
        _softmax_sum_kernel[grid](
            x2, out, stride_row, M, N, BLOCK=BLOCK, NCHUNK=NCHUNK,
            num_warps=4
        )
        if x.dim() == 1:
            return out
        return out.reshape(shape[0], *shape[2:])
