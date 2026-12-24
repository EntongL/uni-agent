import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(x_ptr, w_ptr, o_ptr, E, N, nmb,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    mb = pid % nmb
    nb = pid // nmb
    mr = mb * BM + tl.arange(0, BM)
    nc = nb * BN + tl.arange(0, BN)
    mm = mr < N
    mn = nc < E
    msk = mm[:, None] & mn[None, :]
    idx = tl.load(x_ptr + mr[:, None] * N + nc[None, :], mask=msk, other=0)
    val = tl.load(w_ptr + idx * E + nc[None, :], mask=msk, other=0.0)
    tl.store(o_ptr + mr[:, None] * E + nc[None, :], tl.sigmoid(val), mask=msk)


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
