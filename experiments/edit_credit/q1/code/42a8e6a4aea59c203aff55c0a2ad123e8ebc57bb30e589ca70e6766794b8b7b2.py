import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _identity_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(src_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.p = torch.randn(8)

    def forward(self, x):
        x = x.float().reshape(-1)
        y = torch.empty_like(x)
        n = x.numel()
        _identity_kernel[(triton.cdiv(n, 256),)](x, y, n, BLOCK=256)
        return y
