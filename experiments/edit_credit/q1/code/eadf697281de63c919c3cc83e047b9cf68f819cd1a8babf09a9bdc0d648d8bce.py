import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(
    weight_ptr,
    indices_ptr,
    add_ptr,
    out_ptr,
    D,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    idx = tl.load(indices_ptr + pid)

    w_ptrs = weight_ptr + idx * D + offs_d
    w = tl.load(w_ptrs, mask=mask_d, other=0.0)
    a = tl.load(add_ptr + offs_d, mask=mask_d, other=0.0)
    res = w + a

    out_ptrs = out_ptr + pid * D + offs_d
    tl.store(out_ptrs, res, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = add_value_shape
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        weight = self.embedding.weight
        D = weight.shape[1]
        indices = indices.contiguous()
        B = indices.shape[0]
        S = indices.shape[1]
        flat_idx = indices.view(-1)
        n = flat_idx.numel()

        out = torch.empty((n, D), dtype=weight.dtype, device=weight.device)

        BLOCK_D = triton.next_power_of_2(D)
        _embedding_add_kernel[(n,)](
            weight, flat_idx, self.add_value, out, D, BLOCK_D=BLOCK_D
        )

        return out.view(B, S, D)
