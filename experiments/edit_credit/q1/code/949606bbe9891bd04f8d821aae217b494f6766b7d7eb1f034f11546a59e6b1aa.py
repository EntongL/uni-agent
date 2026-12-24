import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_sigmoid_kernel(
    x_ptr, weight_ptr, out_ptr,
    M, E, D,
    TILE_M: tl.constexpr, TILE_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_d = pid_d * TILE_D + tl.arange(0, TILE_D)

    idx = tl.load(x_ptr + offs_m)
    w_ptrs = weight_ptr + idx[:, None] * D + offs_d[None, :]
    vals = tl.load(w_ptrs)
    vals = tl.sigmoid(vals)
    out_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        D = weight.shape[1]
        M = x.numel()
        flat_x = x.reshape(-1)
        out = torch.empty((M, D), dtype=weight.dtype, device=weight.device)

        TILE_M = 64
        TILE_D = 128
        grid = (triton.cdiv(M, TILE_M), triton.cdiv(D, TILE_D))
        _embedding_sigmoid_kernel[grid](
            flat_x, weight, out, M, weight.shape[0], D,
            TILE_M=TILE_M, TILE_D=TILE_D,
        )
        return out.reshape(x.shape[0], x.shape[1], D)
