import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_or_kernel(idx_x, idx_y, w_x, w_y, out,
                   seq_len, dim,
                   BLOCK_SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_s = pid_s * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    offs_d = pid_d * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    m_s = offs_s < seq_len
    m_d = offs_d < dim
    m2d = m_s[:, None] & m_d[None, :]  # [BLOCK_SEQ, BLOCK_DIM]
    i_x = tl.load(idx_x + offs_s, mask=m_s, other=0)
    i_y = tl.load(idx_y + offs_s, mask=m_s, other=0)
    i_x_c = i_x[:, None]  # [BLOCK_SEQ, 1]
    i_y_c = i_y[:, None]  # [BLOCK_SEQ, 1]
    offs_d_r = offs_d[None, :]  # [1, BLOCK_DIM]
    wrow_x = (i_x_c.to(tl.int32) * dim + offs_d_r)  # [BLOCK_SEQ, BLOCK_DIM]
    wrow_y = (i_y_c.to(tl.int32) * dim + offs_d_r)  # [BLOCK_SEQ, BLOCK_DIM]
    a = tl.load(w_x + wrow_x, mask=m2d, other=0.0)
    b = tl.load(w_y + wrow_y, mask=m2d, other=0.0)
    r = (a != 0.0) | (b != 0.0)
    res = r.to(a.dtype)
    orow = offs_s[:, None] * dim + offs_d_r
    tl.store(out + orow, res, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._vocab_size = int(vocab_size)
        self._embedding_dim = int(embedding_dim)

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        w_x = self.embedding.weight
        w_y = self.embedding.weight
        dev = x.device
        seq_len = int(x.numel())
        dim = int(self._embedding_dim)
        out = torch.empty((seq_len, dim), device=dev, dtype=w_x.dtype)
        if seq_len <= 0:
            return out.reshape(x.shape + (dim,))
        BS = 16
        BD = 32
        s_prog = triton.cdiv(seq_len, BS)
        d_prog = triton.cdiv(dim, BD)
        grid = (s_prog, d_prog)
        _emb_or_kernel[grid](x, y, w_x, w_y, out, seq_len, dim,
                             BLOCK_SEQ=BS, BLOCK_DIM=BD)
        return out.reshape(x.shape + (dim,))
