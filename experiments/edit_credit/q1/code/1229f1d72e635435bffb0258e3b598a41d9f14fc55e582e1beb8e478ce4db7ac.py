import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr,
                                M, K, C, p,
                                BLOCK_C: tl.constexpr):
    j = tl.program_id(0)
    i = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    # x[i, j, c] : stride (K*C, C, 1)
    xv = tl.load(x_ptr + ((i * K + j) * C) + offs_c, mask=c_mask, other=0.0)
    xvf = xv.to(tl.float32)

    # column_j[c] = sum_i |x[i,j,c]|^p ; out[j,i,c] = x[i,j,c] / norm
    # Lp norm: norm = (sum_i |x[i,j,c]|^p)^(1/p).  Power via exp(x*log(y)).
    sum_p = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for ii in tl.range(0, M):
        xjv = tl.load(x_ptr + ((ii * K + j) * C) + offs_c, mask=c_mask, other=0.0)
        sum_p += tl.exp(tl.log(tl.abs(xjv.to(tl.float32))) * p)

    # norm = (sum_p)^(1/p) = exp(log(sum_p)/p)
    norm = tl.exp(tl.log(sum_p) * (1.0 / p))

    out_base = out_ptr + ((j * M + i) * C) + offs_c
    tl.store(out_base, xvf / norm, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        M, K, C = x.shape
        out = torch.empty((K, M, C), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(max(1, C))
        _transpose_normalize_kernel[(K, M)](
            x, out, M, K, C, self.p,
            BLOCK_C=BLOCK_C,
        )
        return out
