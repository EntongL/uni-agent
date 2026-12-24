import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(weight_ptr, index_ptr, out_ptr,
                         seq_len, embedding_dim,
                         BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_DIM)
    mask = d < embedding_dim

    idx = tl.load(index_ptr + pid * seq_len + d)
    w = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)

    res = (w > 0.5).to(tl.uint8)
    tl.store(out_ptr + pid * embedding_dim + d, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.register_buffer(
            "weight",
            torch.empty((num_embeddings, embedding_dim), dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len, embedding_dim = x.shape[0], self.embedding_dim
        out = torch.empty((seq_len, embedding_dim), dtype=torch.bool, device=x.device)
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_gt_kernel[(seq_len,)](
            self.weight, x, out,
            seq_len, embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
