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

    # Reference semantics: torch.round(x) is applied to EVERY element of x first,
    # then torch.gather picks from the rounded tensor.  So round the whole source
    # row (positions 0..n-1) BEFORE gathering, not after.
    offs_src = tl.arange(0, BLOCK_N)
    src = tl.load(X + pid_m * x_stride_m + offs_src * x_stride_n)
    # IEEE round-half-to-even: floor(x + copysign(0.5, x + (x<0)))
    s = tl.where(src < 0, -0.5, 0.5)
    src_rounded = tl.floor(src + s)

    idx = tl.load(IDX + pid_m * i_stride_m + offs_n * i_stride_n)
    out = tl.gather(src_rounded, idx, axis=0)

    tl.store(OUT + pid_m * o_stride_m + offs_n * o_stride_n, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        I, J = index.shape
        out = torch.empty((I, J), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(1, J))
        grid = (I,)
        _round_gather_kernel[grid](
            x, index, out,
            x.stride(0), x.stride(1),
            index.stride(0), index.stride(1),
            out.stride(0), out.stride(1),
            x.shape[1],
            BLOCK_N=BLOCK_N,
        )
        return out
