import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _qkv_attn_kernel(
    X,
    O,
    scale,
    M,
    BN: tl.constexpr,
):
    # One program handles a single query row m.  key = value = X (self-attn).
    # out[m,n] = sum_j p[m,j] * x[j,n],  p[m,j] = softmax over j of (scale * x[m,j])
    m = tl.program_id(0)

    offs_n = tl.arange(0, BN)
    valid_n = offs_n < M

    xm = tl.load(X + m * M + offs_n, mask=valid_n, other=0.0)          # [BN]
    exps = tl.exp(scale * xm)                                            # [BN]
    exps = tl.where(valid_n, exps, 0.0)

    l = tl.sum(exps, 0)
    l = tl.where(l == 0.0, 1.0, l)

    out = tl.zeros([BN], dtype=X.dtype.element_ty)
    for j in tl.range(0, BN):
        pj = tl.where((offs_n == j) & valid_n, exps / l, 0.0)           # [BN]
        xj = tl.load(X + j * M + offs_n, mask=valid_n, other=0.0)       # [BN]
        out += pj * xj

    tl.store(O + m * M + offs_n, out, mask=valid_n)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        BN = triton.next_power_of_2(M)
        o = torch.empty_like(x)
        grid = (M,)
        _qkv_attn_kernel[grid](x, o, self.scaling_factor, M, BN=BN)
        return o
