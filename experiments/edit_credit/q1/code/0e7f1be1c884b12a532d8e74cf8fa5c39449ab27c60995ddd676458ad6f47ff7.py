import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _init_kernel(out_ptr, total, E, seed, BLOCK: tl.constexpr):
    base = tl.program_id(0)
    offs = base * BLOCK + tl.arange(0, BLOCK)
    m = offs < total
    r = offs // E
    c = offs - r * E
    h = (offs.to(tl.uint32) * 1664525 + 1013904223 + (seed & 0xFFFFFFFF).to(tl.uint32))
    h = (h * 2246822519 + 3266489917)
    val = (h.to(tl.float32) / 4294967295.0) * 2.0 - 1.0
    tl.store(out_ptr + offs, val, mask=m)


@triton.jit
def _embed_clip_kernel(emb_ptr, x_ptr, out_ptr, maxnorm_ptr,
                       N, E,
                       BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr):
    base = tl.program_id(0)
    rows = base * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_E)
    row_ok = rows < N
    col_ok = cols < E
    ok = row_ok[:, None] & col_ok[None, :]
    idx = tl.load(x_ptr + rows, mask=row_ok, other=0)
    offs = idx[:, None] * E + cols[None, :]
    v = tl.load(emb_ptr + offs, mask=ok, other=0.0)
    mx = tl.load(maxnorm_ptr)
    out = tl.where(v > mx, mx, v)
    tl.store(out_ptr + offs, out, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)
        self.register_buffer('emb', torch.empty(self.num_embeddings, self.embedding_dim,
                                                dtype=torch.float32))
        self.register_buffer('maxnorm', torch.tensor([self.max_norm], dtype=torch.float32))
        self._initialized = False

    def _ensure_init(self):
        if self._initialized:
            return
        R = self.num_embeddings
        E = self.embedding_dim
        total = R * E
        BLOCK = 256
        _init_kernel[(triton.cdiv(total, BLOCK),)](self.emb, total, E, 123456789,
                                                   BLOCK=BLOCK)
        self._initialized = True

    def forward(self, x):
        x2 = x.reshape(-1)
        N = x2.numel()
        E = self.embedding_dim
        emb = self.emb
        maxnorm = self.maxnorm
        dev = x.device

        if N == 0:
            return torch.empty(0, E, device=dev, dtype=emb.dtype)

        self._ensure_init()
        out = torch.empty((N, E), device=dev, dtype=emb.dtype)
        BLOCK_N = 16
        BLOCK_E = triton.next_power_of_2(max(E, 1))
        _embed_clip_kernel[(triton.cdiv(N, BLOCK_N),)](emb, x2, out, maxnorm, N, E,
                                                       BLOCK_N=BLOCK_N, BLOCK_E=BLOCK_E)
        return out.reshape(x.shape + (E,))
