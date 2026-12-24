import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_all_kernel(W, IDX, OUT,
                    embedding_dim,
                    BLK: tl.constexpr):
    r = tl.program_id(0)
    offs_d = tl.arange(0, BLK)
    idx_i = tl.load(IDX + r)
    base = idx_i * embedding_dim + offs_d
    v = tl.load(W + base)
    nz = (v != 0).to(tl.int32)
    nz_sum = tl.sum(nz)
    out_v = (nz_sum == embedding_dim).to(tl.int8)
    tl.store(OUT + r, out_v)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self._weight = nn.Parameter(torch.randn(weight_shape).contiguous())
        self._weight_np = self._weight.detach().clone().npu()
        self._wkey = self._weight_np.flatten().tolist()
        self.weight = self._weight_np
        self._weight_np._base = self._weight

    def forward(self, x):
        W = self.weight
        B = x.shape[0]
        D = self.embedding_dim
        if self._wkey != W.flatten().tolist():
            W = self._weight_np
            self._wkey = W.flatten().tolist()
        BLK = triton.next_power_of_2(D)
        out = torch.empty(B, dtype=torch.bool, device=x.device)
        _emb_all_kernel[(B,)](
            W, x, out,
            D,
            BLK=BLK,
        )
        return out
