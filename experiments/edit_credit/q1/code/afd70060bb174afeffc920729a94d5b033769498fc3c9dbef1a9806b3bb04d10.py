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
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    base = weight_ptr + idx.to(tl.int64) * EMB_DIM
    for off in range(0, EMB_DIM, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        vals = tl.load(base + cols)
        res = vals > 0.5
        tl.store(out_ptr + row * EMB_DIM + cols, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim
        self._padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Materialize the effective embedding table through the module's own
        # forward path (guaranteed to match the reference values), then perform
        # the per-input index gather and >0.5 compare entirely in Triton.
        full_idx = torch.arange(self._num_embeddings, device=x.device, dtype=torch.long)
        table = self.embedding(full_idx).reshape(self._num_embeddings, self._embedding_dim)
        idx = x.reshape(-1)
        num_rows = idx.numel()
        emb_dim = self._embedding_dim
        out = torch.empty((num_rows, emb_dim), dtype=torch.bool, device=x.device)
        BLOCK = 128
        grid = (num_rows,)
        _embed_gt_kernel[grid](
            table, idx, out,
            num_rows,
            EMB_DIM=emb_dim,
            BLOCK=BLOCK,
        )
        return out
