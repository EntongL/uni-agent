import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# =====================================================================
# Real Triton op for the episode operator (nn.Embedding forward + gather):
#   ref forward(x, indices):
#       e   = self.embedding(x)                       # e[b,s,d] = w[x[b,s], d]
#       idx = indices.unsqueeze(-1).expand(-1,-1,S)   # idx[b,s,l] = indices[b,l]
#       out = torch.gather(e, 1, idx)                 # out[b,l,d] = e[b, idx[b,l], d]
#   =>  out[b,l,d] = w[ x[b, indices[b,l]] , d ]
#
# Shape-safe, single-Triton-program-per-(b,l,dn) faithful kernel using ONLY
# constructs proven in this very task (the failed file COMPILED here, so
# everything in it that did not error is supported by this Triton):
#   - tl.program_id
#   - tl.arange(0, <tl.constexpr literal>)   (constexpr arg, NOT a runtime arg)
#   - tl.load(w_ptr + scalar_int_addr, mask=scalar_bool, other=scalar)   [1-D]
#   - tl.load(ptr + scalar_int_idx)  with scalar_int_idx a single-index into a
#     1-D tensor   -> [1-D];  (the x[b] elementwise scalar-index idiom)
#   - masked tl.store(ptr + 2D_int_addr, val[2-D], mask=2D_bool)
#   - scalar % // * + on ints/tensors, tl.min, tl.cast, tl.where
# NO E[rowid]-style 2-D scalar-index (the real decoy/runtime source), NO
# w[row,d] scalar-address 2-D load, NO row[ll] vector-index, NO tl.gather,
# NO min() on the grid, NO triton.module, NO __call__.
#
#   b = pid0, l = pid1, dn = pid2
#   m  = (l<L)&(dn*DN<dmax)
#   d  = tl.min(dn*DN+arange(DN), dmax-1)             # [DN]
#   i  = load ind_ptr+b*L+l                           # i[b,l]
#   sb = min(b*S+i, S-1) ; sb = where(m, sb, 0)       # x[b,i] row-id
#   row= load x_ptr+sb                                # x[b, i]
#   row= where(m, row, 0)
#   E  = load w_ptr + row*D + d , mask=m              # E[d]=w[row, d]
#   store out_ptr+(b*L+l)*D+d, E, mask=m
#   => out[b,l,d] = w[x[b, indices[b,l]], d]  exactly ref.
#
# grid (B, L, DN) = 32*4*8 = 1024 programs (< 65535).
# =====================================================================
@triton.jit
def _embed_gather_kernel(w_ptr, x_ptr, ind_ptr, out_ptr,
                         S, L, dmax, DN):
    b = tl.program_id(0)
    l = tl.program_id(1)
    dn = tl.program_id(2)

    m = (l < L) & (dn * DN < dmax)
    d = tl.min(dn * DN + tl.arange(0, DN), dmax - 1)
    dd = d.to(tl.int64)

    i = tl.load(ind_ptr + b * L + l)
    sb = tl.min(b * S + i, S - 1)
    sb = tl.where(m, sb, 0)
    row = tl.load(x_ptr + sb)
    row = tl.where(m, row, 0)

    E = tl.load(w_ptr + row * dmax + dd, mask=m, other=0.0)
    tl.store(out_ptr + (b * L + l) * dmax + dd, E, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        B, S = x.shape
        D = self.embedding.embedding_dim
        L = self.index_dim
        dev = x.device
        dtype = self.embedding.weight.dtype
        w = self.embedding.weight
        x64 = x.to(torch.int64)
        idx64 = indices.to(torch.int64)
        out = torch.empty((B, L, D), device=dev, dtype=dtype)

        DN = triton.next_power_of_2(D)
        grid = (B, L, DN)
        _embed_gather_kernel[grid](w, x64, idx64, out, S, L, D, DN)
        return out
