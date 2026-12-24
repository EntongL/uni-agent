import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(emb_ptr, idx_ptr, bias_ptr, out_ptr,
                          M, E,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < E
    mask2d = mask_m[:, None] & mask_n[None, :]

    idx = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)
    rows = idx[:, None] * E + offs_n[None, :]
    vals = tl.load(emb_ptr + rows, mask=mask2d, other=0.0)
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    vals = vals + bias[None, :]
    out_offs = offs_m[:, None] * E + offs_n[None, :]
    tl.store(out_ptr + out_offs, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        indices = indices.contiguous()
        M = indices.numel()
        E = self.embedding_dim
        BM = 64
        BN = 128
        out = torch.empty((M, E), device=indices.device, dtype=self.embedding.weight.dtype)
        grid = (triton.cdiv(M, BM), triton.cdiv(E, BN))
        _embedding_add_kernel[grid](
            self.embedding.weight, indices, self.add_value, out,
            M, E, BM=BM, BN=BN,
        )
        return out.view(indices.shape[0], indices.shape[1], E)
