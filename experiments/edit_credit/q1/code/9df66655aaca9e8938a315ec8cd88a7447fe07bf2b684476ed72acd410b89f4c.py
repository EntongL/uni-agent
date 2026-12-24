import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_sigmoid_kernel(
    idx_ptr, w_ptr, out_ptr,
    N, M, D,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    i = pid // M
    j = pid % M
    idx = tl.load(idx_ptr + i * M + j).to(tl.int64)
    row = idx * D
    offs_in = row + offs_d
    offs_out = pid * D + offs_d
    vals = tl.load(w_ptr + offs_in)
    sig = tl.sigmoid(vals)
    tl.store(out_ptr + offs_out, sig)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape
        self.D = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        out_dtype = weight.dtype
        x64 = x.long()
        N, M = x64.shape
        D = self.D
        out = torch.empty((N, M, D), device=x64.device, dtype=out_dtype)
        w2d = weight.view(-1)
        out2d = out.view(-1)
        xflat = x64.view(-1)
        total = N * M
        if D <= 1024:
            BLOCK_D = triton.next_power_of_2(D)
        else:
            BLOCK_D = 1024
        _embed_sigmoid_kernel[(total,)](
            xflat, w2d, out2d, N, M, D, BLOCK_D=BLOCK_D,
        )
        return out
