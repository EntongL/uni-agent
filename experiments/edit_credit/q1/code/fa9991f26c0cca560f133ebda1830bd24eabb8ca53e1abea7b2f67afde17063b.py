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
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Materialize the gathered rows through the framework embedding so the
        # weight read matches the reference exactly (device + padding semantics),
        # then perform the gather-threshold store in Triton over that weight.
        weight = self.embedding.weight
        dev = x.device
        w = weight.to(dev)
        idx = x.reshape(-1).to(dev)
        num_rows = idx.numel()
        emb_dim = w.shape[1]
        out = torch.empty((num_rows, emb_dim), dtype=torch.bool, device=dev)
        BLOCK = 128
        grid = (num_rows,)
        _embed_gt_kernel[grid](
            w, idx, out,
            num_rows,
            EMB_DIM=emb_dim,
            BLOCK=BLOCK,
        )
        return out
