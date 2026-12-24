import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    table_ptr,      # *float32 [num_embeddings, embedding_dim]
    idx_ptr,        # *int32/int64 [num_rows]
    out_ptr,        # *int8 [num_rows, embedding_dim]
    idx_stride,     # element stride between consecutive input rows (seq_len)
    NROWS,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    dmask = d < DIM
    idx = tl.load(idx_ptr + row * idx_stride)
    vals = tl.load(table_ptr + idx * DIM + d, mask=dmask, other=0.0)
    res = (vals > 0.5).to(tl.int8)
    tl.store(out_ptr + row * DIM + d, res, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        table = self.embedding.weight
        dim = table.shape[1]
        x = x.contiguous()
        buf = torch.empty(
            x.shape, dtype=torch.int8, device=x.device
        )
        NROWS = x.numel()
        BLOCK_D = triton.next_power_of_2(dim)
        if NROWS > 0:
            _embedding_gt_kernel[(NROWS,)](
                table,
                x,
                buf,
                x.stride(0) if x.dim() > 1 else 1,
                NROWS,
                DIM=dim,
                BLOCK_D=BLOCK_D,
            )
        return buf.to(torch.bool)
