import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    weight_ptr,          # [num_embeddings, embedding_dim]
    x_ptr,               # [batch_size, seq_len] int64
    out_ptr,             # [batch_size, seq_len, embedding_dim] bool
    n_tokens,
    embedding_dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK)
    mask_d = offs_d < embedding_dim

    idx = tl.load(x_ptr + pid)
    w = tl.load(weight_ptr + idx * embedding_dim + offs_d, mask=mask_d, other=0.0)

    # torch.gt(self.embedding(x), 0.5) -> boolean tensor, matching the reference dtype.
    out = w > 0.5
    tl.store(out_ptr + pid * embedding_dim + offs_d, out, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_tokens = x.numel()
        out = torch.empty(
            (x.shape[0], x.shape[1], self.embedding_dim),
            dtype=torch.bool,
            device=x.device,
        )
        BLOCK = triton.next_power_of_2(self.embedding_dim)
        _embedding_gt_kernel[(n_tokens,)](
            self.weight,
            x,
            out,
            n_tokens,
            self.embedding_dim,
            BLOCK=BLOCK,
        )
        return out
