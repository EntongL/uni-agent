import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    weight_ptr, x_ptr, out_ptr,
    EMB_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    cols = tl.arange(0, BLOCK)
    mask = cols < EMB_DIM
    vals = tl.load(weight_ptr + idx.to(tl.int64) * EMB_DIM + cols, mask=mask)
    res = vals > 0.5
    tl.store(out_ptr + row * EMB_DIM + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        dev = weight.device
        idx = x.reshape(-1).to(dev)
        num_rows = idx.numel()
        emb_dim = weight.shape[1]
        out = torch.empty(tuple(x.shape) + (emb_dim,), dtype=torch.bool, device=dev)
        BLOCK = 512
        grid = (num_rows,)
        _embed_gt_kernel[grid](
            weight, idx, out,
            EMB_DIM=emb_dim,
            BLOCK=BLOCK,
        )
        return out
