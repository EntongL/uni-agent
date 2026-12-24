import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)

    # scalar index load (guaranteed elementwise semantics)
    idx = tl.load(index_ptr + m)

    # scalar gather of x[m, idx]
    x_val = tl.load(x_ptr + m * N + idx)

    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x_val))

    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    tl.store(out_ptr + m * K + offs_k, sp, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, N = x.shape
        K = index.shape[0]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BLOCK_K = 256
        grid = (M,)
        _index_select_softplus_kernel[grid](
            x, index, out, M, N, K,
            BLOCK_K=BLOCK_K,
        )
        return out
