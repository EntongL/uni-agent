import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_sigmoid(idx_ptr, w_ptr, out_ptr,
                   seq_len, M, E,
                   BM: tl.constexpr, BE: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    re = pid_e * BE + tl.arange(0, BE)
    rd = tl.arange(0, BLOCK_D)
    mm = rm[:, None]
    ee = re[None, :]
    rmask = (rm < seq_len)[:, None] & (re < M)[None, :]

    # idx has shape (BM, BE)
    idx = tl.load(idx_ptr + mm * M + ee, mask=rmask, other=0)
    # w has shape (BM, BE, BLOCK_D)
    w = tl.load(w_ptr + idx[:, :, None] * E + rd[None, None, :], mask=rmask[:, :, None])
    sig = tl.sigmoid(w)
    optr = out_ptr + (mm * (M * E))[:, :, None] + (ee * E)[:, :, None] + rd[None, None, :]
    tl.store(optr, sig, mask=rmask[:, :, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        w = self.embedding.weight
        seq_len, M = x.shape
        E = w.shape[1]
        out = torch.empty((seq_len, M, E), dtype=w.dtype, device=w.device)
        idx = x.contiguous().view(-1)
        w2d = w.contiguous()

        BM = 4
        BE = 4
        grid = (triton.cdiv(seq_len, BM), triton.cdiv(M, BE))
        _embed_sigmoid[grid](idx, w2d, out, seq_len, M, E,
                             BM=BM, BE=BE, BLOCK_D=E)
        return out
