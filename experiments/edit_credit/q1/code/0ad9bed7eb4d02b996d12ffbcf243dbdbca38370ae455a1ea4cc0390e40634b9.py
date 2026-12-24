import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_silu_kernel(x, weight, bias, linear_bias, out,
                                 batch_size, in_features, out_features,
                                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N
    rm = row_start + tl.arange(0, BLOCK_M)
    rn = col_start + tl.arange(0, BLOCK_N)
    rm_mask = rm < batch_size
    rn_mask = rn < out_features

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x.dtype.element_ty)
    for k in range(0, in_features, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        xk = tl.load(x + rm[:, None] * in_features + rk[None, :],
                     mask=rm_mask[:, None], other=0)
        # weight is (out_features, in_features); load weight[rn, rk]
        wk = tl.load(weight + rn[:, None] * in_features + rk[None, :],
                     mask=rn_mask[:, None], other=0)
        acc += tl.dot(xk, tl.trans(wk))

    # add linear bias (over out_features) and the model bias
    lb = tl.load(linear_bias + rn, mask=rn_mask, other=0)
    mb = tl.load(bias + rn, mask=rn_mask, other=0)
    acc = acc + (lb + mb)[None, :]

    # softplus
    sp = tl.fmax(acc, 0) + tl.log1p(tl.exp(-tl.abs(acc)))
    # silu
    silu = sp * (tl.sigmoid(sp))
    tl.store(out + rm[:, None] * out_features + rn[None, :], silu,
             mask=rm_mask[:, None] & rn_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(batch_size, BLOCK_M), triton.cdiv(self.out_features, BLOCK_N))
        _linear_softplus_silu_kernel[grid](
            x, self.linear.weight, self.bias, self.linear.bias, out,
            batch_size, self.in_features, self.out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
