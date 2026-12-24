import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(X, IDX, OUT,
                         x_stride_m, x_stride_n,
                         i_stride_m, i_stride_n,
                         o_stride_m, o_stride_n,
                         n,
                         BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    idx = tl.load(IDX + pid_m * i_stride_m + offs_n * i_stride_n)
    x = tl.load(X + pid_m * x_stride_m + idx * x_stride_n)
    xr = tl.math.round(x)
    tl.store(OUT + pid_m * o_stride_m + offs_n * o_stride_n, xr)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        if x.dim() == 2:
            B, N = x.shape
            I, J = index.shape
        else:
            B, N = x.shape[0], x.shape[1]
            I, J = index.shape[0], index.shape[1]
        out = torch.empty((I, J), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(1, J))
        grid = (I,)
        _round_gather_kernel[grid](
            x, index, out,
            x.stride(0), x.stride(1),
            index.stride(0), index.stride(1),
            out.stride(0), out.stride(1),
            N,
            BLOCK_N=BLOCK_N,
        )
        return out
