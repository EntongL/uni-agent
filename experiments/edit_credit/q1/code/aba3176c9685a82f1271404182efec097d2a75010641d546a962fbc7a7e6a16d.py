import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused embedding + torch.all(dim=1) kernel.
#   F.embedding(idx, weight) -> E[b, d] = weight[idx[b], d]
#   torch.all(E, dim=1)      -> out[b]  = AND_d (E[b, d] != 0)
# torch.all on float treats a value as "true" iff it != 0.
# out[b] == True  <=>  count_d(E[b, d] != 0) == D
# idx:  int64 [B]
# weight: fp32 [N, D]
# out:  bool  [B]
# grid = (B,)  ; each program handles one batch row over the whole D dim.
@triton.jit
def _emb_all_kernel(idx_ptr, weight_ptr, out_ptr,
                    D,
                    BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    idx = tl.load(idx_ptr + b)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    wrow = weight_ptr + idx * D
    vals = tl.load(wrow + offs, mask=mask, other=0.0)
    nz = ((vals != 0.0) & mask).to(tl.int32)
    cnt = tl.sum(nz, 0)
    res = (cnt == D)
    tl.store(out_ptr + b, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight_shape = tuple(weight_shape)

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight
        N, D = weight.shape
        B = x.shape[0]

        out = torch.empty((B,), device=x.device, dtype=torch.bool)

        if B == 0:
            return out

        if D > 0:
            BLOCK_SIZE = triton.next_power_of_2(max(int(D), 1))
            _emb_all_kernel[(B,)](x, weight, out, D, BLOCK_SIZE=BLOCK_SIZE)
        else:
            out.fill_(True)

        return out
