import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     M, C, N,
                     BLOCK_N: tl.constexpr):
    # Each program handles one row (contiguous N elements at a fixed dim0,dim2).
    row = tl.program_id(0)
    xbase = x_ptr + row * C * N
    m = tl.full((BLOCK_N,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for c in range(C):
        cols = tl.arange(0, BLOCK_N)
        offs = c * N + cols
        v = tl.load(xbase + offs)
        m = tl.maximum(m, v)
    logv = tl.log2(m)
    cols = tl.arange(0, BLOCK_N)
    tl.store(out_ptr + row * N + cols, logv)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape [..., C, N] with dim=1 (channel) reduction; keepdim=True.
        # Last two dims are (C, N); C contiguous-blocks of N contiguous elems.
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
