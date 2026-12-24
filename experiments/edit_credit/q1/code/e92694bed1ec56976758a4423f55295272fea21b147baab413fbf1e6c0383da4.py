import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    softmax = e / tl.sum(e, axis=0)
    result = tl.sum(softmax, axis=0) / N
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 1:
            rows, cols = x.shape[0], x.shape[1]
            out = torch.empty(rows, device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(cols)
            _softmax_mean_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
            return out
        else:
            # dim == 0: softmax and mean along axis 0
            rows, cols = x.shape[0], x.shape[1]
            out = torch.empty(cols, device=x.device, dtype=x.dtype)
            BLOCK_M = triton.next_power_of_2(rows)

            @triton.jit
            def _kernel_dim0(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
                col = tl.program_id(0)
                r = tl.arange(0, BLOCK_M)
                mask = r < M
                v = tl.load(x_ptr + r * N + col, mask=mask, other=float('-inf'))
                v = v - tl.max(v, axis=0)
                e = tl.exp(v)
                softmax = e / tl.sum(e, axis=0)
                result = tl.sum(softmax, axis=0) / M
                tl.store(out_ptr + col, result)

            _kernel_dim0[(cols,)](x, out, rows, cols, BLOCK_M=BLOCK_M)
            return out
