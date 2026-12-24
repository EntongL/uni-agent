import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(
    weight_ptr,          # *fp32 (num_embeddings, embedding_dim)
    idx_ptr,             # *int32 (batch,)
    out_ptr,             # *i8 (batch,)
    E,                   # num_embeddings (int32)
    D,                   # embedding_dim (int32)
    D_pow2,              # next_pow2(D) (int32)
    B,                   # batch_size (int32)
):
    pid = tl.program_id(0)
    d_off = tl.arange(0, D_pow2)
    mask = d_off < D
    # row-major index of x[pid]
    idx = tl.load(idx_ptr + pid)
    base = weight_ptr + idx * D
    vals = tl.load(base + d_off, mask=mask, other=0.0)
    nz = (vals != 0.0)
    # force out-of-range lanes (never all=True) so reduction only spans valid d
    nz = tl.where(mask, nz, 0)
    all_true = tl.reduce(nz, 0, tl.maximum)
    out_val = tl.where(all_true, 1, 0)
    tl.store(out_ptr + pid, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        w = self.weight.contiguous()
        B = int(x.numel())
        E = int(w.shape[0])
        D = int(w.shape[1])
        D_pow2 = max(1, triton.next_power_of_2(D))
        out = torch.empty((B,), dtype=torch.int8, device=w.device)
        _embed_all_kernel[(B,)](w, x, out, E, D, D_pow2, B)
        return out.view(B).to(torch.bool)
