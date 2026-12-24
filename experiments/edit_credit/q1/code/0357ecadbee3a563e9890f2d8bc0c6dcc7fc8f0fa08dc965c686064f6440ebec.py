import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_all_kernel(W, IDX, OUT,
                    num_embeddings, embedding_dim, batch_size,
                    BLK):
    r = tl.program_id(0)
    i = IDX + r
    offs_d = tl.arange(0, BLK)
    offs_d = tl.where(offs_d < embedding_dim, offs_d, 0)
    idx_i = tl.load(IDX + i)
    base = idx_i * embedding_dim + offs_d
    v = tl.load(W + base)
    nz = (v != 0).to(tl.int32)
    nz_sum = tl.sum(nz)
    out_v = (nz_sum == embedding_dim).to(tl.int8)
    tl.store(OUT + i, out_v)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        weight = self.weight
        B = x.shape[0]
        D = self.embedding_dim
        BLK = triton.next_power_of_2(max(1, D))
        out = torch.empty(B, dtype=torch.bool, device=x.device)
        _emb_all_kernel[(B,)](
            weight, x, out,
            self.num_embeddings, D, B,
            BLK=BLK,
        )
        return out
