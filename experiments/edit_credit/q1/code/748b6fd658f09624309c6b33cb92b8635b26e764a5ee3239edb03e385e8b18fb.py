import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(x_ptr, w_ptr, o_ptr, E, N, num_m_blocks,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    mb = pid % num_m_blocks
    nb = pid // num_m_blocks
    m0 = mb * BM
    n0 = nb * BN
    mr = tl.arange(0, BM)
    nr = tl.arange(0, BN)
    mc = m0 + mr
    nc = n0 + nr
    mm = mc < N
    mn = nc < E
    msk = mm[:, None] & mn[None, :]
    idx = tl.load(x_ptr + mc[:, None] * N + nc[None, :], mask=msk, other=0)
    val = tl.load(w_ptr + idx * E + nc[None, :], mask=msk, other=0.0)
    tl.store(o_ptr + mc[:, None] * E + nc[None, :], tl.sigmoid(val), mask=msk)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        w = self.embedding.weight
        M, N = x.shape
        E = w.shape[1]
        out = torch.empty((M, E), device=x.device, dtype=w.dtype)
        BM = 8
        BN = 128
        nmb = triton.cdiv(M, BM)
        nnb = triton.cdiv(E, BN)
        grid = (nmb * nnb,)
        _emb_sigmoid_kernel[grid](x, w, out, E, N, nmb, BM, BN)
        return out
