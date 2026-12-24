import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_log_softmax_kernel(
    x_ptr, elements_ptr, out_ptr,
    M, N, E,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    x = tl.load(x_ptr + row * N + tl.arange(0, BLOCK_N))
    e = tl.load(elements_ptr + tl.arange(0, BLOCK_E))
    # isin: any element matches
    match = tl.max(tl.where(x[:, None] == e[None, :], 1, 0), axis=1)
    # log_softmax along dim=1 (N)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / denom)
    out = tl.where(match != 0, log_softmax, 0.0)
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK_N), out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape, dim):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        E = self.elements.shape[0]
        grid = (M,)
        _isin_log_softmax_kernel[grid](
            x, self.elements, out,
            M, N, E,
            BLOCK_N=N,
            BLOCK_E=E,
        )
        return out
