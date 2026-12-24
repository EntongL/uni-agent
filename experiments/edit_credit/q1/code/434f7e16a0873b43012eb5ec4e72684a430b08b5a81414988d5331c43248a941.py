import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_round_kernel(emb_ptr, idx_ptr, out_ptr, idx_dtype, dim, RMAX,
                            BLOCK_DIM: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    idx = tl.load(idx_ptr + pid_r).to(idx_dtype)
    r0 = pid_r * BLOCK_R
    r = r0 + tl.arange(0, BLOCK_R)
    d = pid_c * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    rm = r < RMAX
    dm = d < dim
    rmask = rm[:, None]
    dmask = dm[None, :]
    off = r[:, None] * dim + d[None, :]
    emb_mask = rmask & dmask
    v = tl.load(emb_ptr + idx[:, None] * dim + off, mask=emb_mask)
    rr = tl.round(v)
    tl.store(out_ptr + off, rr, mask=emb_mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self._emb = torch.empty((vocab_size, embedding_dim), dtype=torch.float32)
        self._emb_copied = False

    def _ensure_weights(self, x):
        if not self._emb_copied:
            with torch.no_grad():
                self._emb.copy_(x)
            self._emb_copied = True
        return self._emb

    def forward(self, x):
        emb = self._ensure_weights(x)
        idx = x.reshape(-1)
        dim = self.embedding_dim
        RMAX = idx.numel()
        out = torch.empty((RMAX, dim), dtype=emb.dtype, device=x.device)
        if dim > 0 and RMAX > 0:
            BLOCK_DIM = max(16, triton.next_power_of_2(dim))
            BLOCK_R = max(1, min(32, triton.cdiv(RMAX, 32)))
            _embedding_round_kernel[(triton.cdiv(RMAX, BLOCK_R), triton.cdiv(dim, BLOCK_DIM))](
                emb, idx, out, x.dtype, dim, RMAX,
                BLOCK_DIM=BLOCK_DIM, BLOCK_R=BLOCK_R,
            )
        return out.view(x.shape + (dim,))
