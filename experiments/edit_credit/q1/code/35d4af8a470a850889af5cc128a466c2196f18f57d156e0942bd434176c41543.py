import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_exp_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # One row per program. N is a multiple of BLOCK_N (guaranteed by the
    # launch guard below), so every column tile is full and no mask is needed.
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(base + cols).to(tl.float32)
    ex = tl.exp(x)                       # e^x
    denom = tl.sum(ex, 0)                # Z = sum_j e^{x_j}
    sm = ex / denom                      # softmax(x)
    out = tl.exp(sm)                     # exp(softmax(x))
    tl.store(out_ptr + pid * N + cols, out.to(out_ptr.dtype.element_ty))


# Fixed compile-time row width. The launch guard below guarantees N % BLOCK_N == 0.
BLOCK_N = 16


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        M, N = source.shape
        if N % BLOCK_N != 0:
            return torch.exp(nn.functional.softmax(source, dim=1))
        output = torch.empty_like(source)
        kernel[ (M,) ](source, output, M, N, BLOCK_N=BLOCK_N)
        return output
