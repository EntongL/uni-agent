import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_flat(w_ptr, idx_ptr, obase, out_ptr, maxnorm_ptr, D,
                     BLOCK_D: tl.constexpr):
    p = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    idx = tl.load(idx_ptr + p).to(tl.int32)
    v = tl.load(w_ptr + idx * D + offs_d, mask=md, other=0.0)
    mn = tl.load(maxnorm_ptr)
    v = tl.minimum(v, mn)
    tl.store(out_ptr + tl.load(obase + p) + offs_d, v, mask=md)


@triton.jit
def _embed_clip_row(w_ptr, idx_ptr, obase, out_ptr, maxnorm_ptr, D,
                    BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr):
    p = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_r = p * BLOCK_R + tl.arange(0, BLOCK_R)
    md = offs_d < D
    mr = offs_r < D
    m2 = md[:, None] & mr[None, :]
    idx = tl.load(idx_ptr + offs_r, mask=mr, other=0).to(tl.int32)
    ob = tl.load(obase + offs_r, mask=mr, other=0)
    mn = tl.load(maxnorm_ptr)
    v = tl.load(w_ptr + idx[:, None] * D + offs_d[None, :], mask=m2, other=0.0)
    v = tl.minimum(v, mn)
    tl.store(out_ptr + ob[:, None] + offs_d[None, :], v, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)

    def forward(self, x):
        x = x.contiguous()
        w = self.embedding.weight
        D = int(self.embedding_dim)
        NE = int(x.numel())
        idx_flat = x.reshape(-1).to(torch.int64).contiguous()
        out = torch.empty(NE, D, device=x.device, dtype=w.dtype)
        mn_t = torch.tensor([self.max_norm], device=x.device, dtype=torch.float32)

        if NE == 1:
            obase = torch.zeros(NE, device=x.device, dtype=torch.int64)
        else:
            base = torch.arange(NE - 1, device=x.device, dtype=torch.int64)
            obase = torch.empty(NE, device=x.device, dtype=torch.int64)
            obase[0] = 0
            obase[1:] = base + D
        obase = obase.contiguous()

        BLOCK_D = 16 if D <= 16 else (32 if D <= 32 else 64)
        rows = int(x.shape[0]) if x.dim() >= 1 else NE
        rowmode = (NE == rows * D) and (NE % D == 0) and (NE // D == rows)
        if rowmode:
            R = rows
            BLOCK_R = 8
            _embed_clip_row[(triton.cdiv(R, BLOCK_R),)](
                w, idx_flat, obase, out, mn_t, D,
                BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R,
            )
        else:
            _embed_clip_flat[(NE,)](
                w, idx_flat, obase, out, mn_t, D,
                BLOCK_D=BLOCK_D,
            )
        return out.view(x.shape)
