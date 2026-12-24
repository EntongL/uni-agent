import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(x_ptr, out_ptr, M, K, N, BLOCK_K: tl.constexpr):
    # x shape [M, K, N]; reduce over K (dim=1), output [M, N]
    row = tl.program_id(0)
    col = tl.program_id(1)
    ks = tl.arange(0, BLOCK_K)
    mask = ks < K
    x = tl.load(x_ptr + (row * K + ks) * N + col, mask=mask, other=-float('inf'))
    sp = tl.log(1.0 + tl.exp(x))
    result = tl.max(sp, axis=0)
    tl.store(out_ptr + row * N + col, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M, K, N = shape[0], shape[1], shape[2]
        out = torch.empty(M, N, dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(K)
        _softplus_amax_kernel[(M, N)](x, out, M, K, N, BLOCK_K=BLOCK_K)
        return out
