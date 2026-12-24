import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    weight_ptr,
    x_ptr,
    out_ptr,
    embedding_dim,
    BLK_E,
    BLK_D,
):
    # each program handles BLK_E rows of the input sequence and full embedding_dim
    row0 = tl.program_id(0) * BLK_E
    d = tl.arange(0, BLK_D)
    e = tl.arange(0, BLK_E)

    x_mask = e < BLK_E
    # load token ids for these rows (batch-major flatten of x)
    # x is (B, L); we flatten by row index r in [0, B*L). row0 indexes flattened rows.
    ids = tl.load(x_ptr + row0 + e, mask=x_mask, other=0)

    # gather weight rows: ids[e, None] * embedding_dim + d[None, :]
    offs = ids[:, None].to(tl.int64) * embedding_dim + d[None, :]
    vals = tl.load(weight_ptr + offs, mask=x_mask[:, None], other=0.0)
    vals = tl.math.tanh(vals)
    tl.store(out_ptr + offs, vals, mask=x_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        weight = self.embedding.weight
        B, L = x.shape
        E = self.embedding_dim
        N = B * L

        out = torch.empty((B, L, E), dtype=weight.dtype, device=weight.device)

        BLK_D = triton.next_power_of_2(E)
        BLK_E = 16

        grid = (triton.cdiv(N, BLK_E),)
        _embedding_tanh_kernel[grid](
            weight,
            x,
            out,
            E,
            BLK_E,
            BLK_D,
        )
        return out
