import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_gate_kernel(x_ptr, out_ptr, I, K,
                     BLOCK_K: tl.constexpr,
                     BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    offs_k = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_i = tl.arange(0, BLOCK_I)
    # first-half, stride 2K=256: gate candidate g[b,i] = a[b,i] * sigmoid(a[b,i])
    a = tl.load(x_ptr + offs_k[:, None] * (2 * K) + offs_i[None, :])
    g = a * tl.sigmoid(a)
    optr = out_ptr + offs_k[:, None] * I + offs_i[None, :]
    tl.store(optr, g)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B, S = x.shape
        I = self.index_size
        K = S // 2
        out = torch.empty((B, I), device=x.device, dtype=x.dtype)
        BLOCK_I = triton.next_power_of_2(I)
        BLOCK_K = 8
        grid = (triton.cdiv(K, BLOCK_K),)
        _glu_gate_kernel[grid](x, out, I, K,
                               BLOCK_K=BLOCK_K, BLOCK_I=BLOCK_I)
        return out
