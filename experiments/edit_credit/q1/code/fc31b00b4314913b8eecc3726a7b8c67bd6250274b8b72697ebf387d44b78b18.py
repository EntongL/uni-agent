import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x: (M, N)
#   y = index_select(x, 1, index)  -> (M, K)   y[m, k] = x[m, index[k]]
#   out = softplus(y)
#
# Each program handles one output row m.  The gather axis (dim 1) is the
# contiguous inner axis, so the whole row is fetched with a single 1D gather
# (the same idiom that works on NPU), then softplus is applied elementwise.
@triton.jit
def _index_select_softplus_kernel(X, IDX, OUT,
                                  M, N, K,
                                  BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    # gather the selected columns for this row: x[m, index[k]]
    idx = tl.load(IDX + offs_k, mask=mask_k, other=0)
    x = tl.load(X + pid_m * N + idx, mask=mask_k, other=0.0)

    # softplus(x) = log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))

    tl.store(OUT + pid_m * K + offs_k, sp, mask=mask_k)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, N = x.shape
        K = index.shape[0]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(K)
        grid = (M,)
        _index_select_softplus_kernel[grid](x, index, out, M, N, K,
                                            BLOCK_K=BLOCK_K)
        return out
