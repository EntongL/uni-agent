import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(X, Y, Out,
                         EMB_DIM,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * EMB_DIM
    y_base = Y + row * EMB_DIM

    dot_sum = tl.zeros((), dtype=X.dtype.element_ty)
    xx_sum = tl.zeros((), dtype=X.dtype.element_ty)
    yy_sum = tl.zeros((), dtype=Y.dtype.element_ty)

    for start in tl.range(0, EMB_DIM, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < EMB_DIM
        x = tl.load(x_base + offs, mask=mask)
        y = tl.load(y_base + offs, mask=mask)
        xf = x.to(tl.float32)
        yf = y.to(tl.float32)
        dot_sum += tl.sum(xf * yf)
        xx_sum += tl.sum(xf * xf)
        yy_sum += tl.sum(yf * yf)

    denom = tl.sqrt(xx_sum) * tl.sqrt(yy_sum)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot_sum / denom
    sim = tl.minimum(tl.maximum(sim, 0.0), 1.0)
    tl.store(Out + row, sim)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        EMB_DIM = self.embedding_dim
        out = torch.empty((N,), device=x.device, dtype=torch.float32)

        # choose block size power of 2 >= emb_dim capped
        BLOCK_SIZE = triton.next_power_of_2(EMB_DIM)
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024

        _cosine_clamp_kernel[(N,)](x, y, out, EMB_DIM, BLOCK_SIZE=BLOCK_SIZE)
        return out


embedding_dim = 128


def get_inputs():
    x = torch.randn(64, embedding_dim)
    y = torch.randn(64, embedding_dim)
    return [x, y]


def get_init_inputs():
    return [embedding_dim]
