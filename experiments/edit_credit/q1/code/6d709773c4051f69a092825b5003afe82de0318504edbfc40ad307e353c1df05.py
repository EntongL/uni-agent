import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    weight_ptr, x_ptr, out_ptr,
    num_rows,
    EMB_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # each program handles one index element across the embedding dim
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    base = weight_ptr + idx * EMB_DIM
    for off in range(0, EMB_DIM, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        vals = tl.load(base + cols)
        res = (vals > 0.5).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * EMB_DIM + cols, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        idx = x.reshape(-1)
        num_rows = idx.numel()
        emb_dim = weight.shape[1]
        out = torch.empty((num_rows, emb_dim), dtype=torch.bool, device=weight.device)
        BLOCK = 256
        grid = (num_rows,)
        _embed_gt_kernel[grid](
            weight, idx, out,
            num_rows,
            EMB_DIM=emb_dim,
            BLOCK=BLOCK,
        )
        return out
