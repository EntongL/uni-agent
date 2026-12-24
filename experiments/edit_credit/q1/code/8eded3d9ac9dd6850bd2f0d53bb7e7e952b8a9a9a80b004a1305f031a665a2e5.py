import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _self_attn_mean_kernel(X, OUT,
                           N,
                           scale,
                           BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = X + b * N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # scores[i,j] = x_i . x_j  (Q=K=x, symmetric)
    scores = tl.dot(x[:, None], x[None, :]) * scale

    row_max = tl.max(scores, axis=1)
    e = tl.exp(scores - row_max[:, None])
    denom = tl.sum(e, axis=1)

    # mean_j e[i,j] x_j = (e @ x) / denom  ->  x @ (e^T) / denom
    mean = tl.dot(e, x[None, :].T)
    mean = tl.trans(mean)  # shape (BLOCK, BLOCK) rows = i
    mean = mean / denom[:, None]

    tl.store(OUT + b * N + offs, mean.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            B, N = x.shape
        else:
            x = x.reshape(x.shape[0], -1)
            B, N = x.shape

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16
        _self_attn_mean_kernel[(B,)](x, out, N, self.scaling_factor,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
