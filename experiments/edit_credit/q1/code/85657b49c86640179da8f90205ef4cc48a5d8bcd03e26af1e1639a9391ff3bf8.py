import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(x_ptr, w_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.load(x_ptr + pid)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    v = tl.load(w_ptr + r * D + offs, mask=m, other=1.0)
    nz = (v != 0.0).to(tl.int8)
    nz = tl.where(m, nz, 1)
    allbit = tl.min(nz, 0)
    tl.store(out_ptr + pid, allbit)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self._init_embed = F.embedding(torch.randint(num_embeddings, (1,)), self.weight)

    def forward(self, x):
        B = x.shape[0]
        D = self.embedding_dim
        bu = torch.empty((B,), device=x.device, dtype=torch.uint8)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _embed_all_kernel[(B,)](x, self.weight, bu, D, BLOCK_D=BLOCK_D)
        return bu.to(torch.bool)
