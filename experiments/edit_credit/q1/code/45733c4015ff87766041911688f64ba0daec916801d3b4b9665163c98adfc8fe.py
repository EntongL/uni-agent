import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     M, C, N,
                     BLOCK_N: tl.constexpr):
    # row covers one (dim0,dim2) output position; reduce max over dim1 (C), N contiguous.
    row = tl.program_id(0)
    xbase = x_ptr + row * C * N
    m = float("-inf")
    for c in range(C):
        cols = tl.arange(0, BLOCK_N)
        v = tl.load(xbase + c * N + cols)
        m = tl.maximum(m, tl.max(v, 0))
    logv = tl.log2(m)
    cols = tl.arange(0, BLOCK_N)
    tl.store(out_ptr + row * N + cols, logv)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.shape[-1]
        C = x.shape[-2]
        M = x.numel() // (C * N)
        out_shape = list(x.shape)
        out_shape[-2] = 1
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_log2_kernel[(M,)](x, out, M, C, N, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.randn(64, 128, 512, 1024)
    return [x]


def get_init_inputs():
    return []
