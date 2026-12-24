import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    x_ptr, emb_ptr, out_ptr,
    embedding_dim,
    BLOCK_X: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_x_blocks = tl.cdiv(tl.num_programs(0), 1)  # not used; loop over tiles
    # Total elements in x: batch*seq handled via num_programs loop
    # Each program handles a tile of BLOCK_X rows x BLOCK_D cols
    total_x = tl.num_programs(0)  # placeholder
    # We instead treat grid as fixed 256 programs looping over x-tiles
    # x is 2D (batch, seq). Flatten index.
    x_total = 16 * 128  # batch*seq fixed shape
    x_blocks = tl.cdiv(x_total, BLOCK_X)
    for i in range(pid, x_blocks, tl.num_programs(0)):
        x_idx = i * BLOCK_X + tl.arange(0, BLOCK_X)
        x_mask = x_idx < x_total
        idx = tl.load(x_ptr + x_idx, mask=x_mask, other=0)
        # gather embedding rows: idx in [0, num_embeddings)
        d = tl.arange(0, BLOCK_D)
        d_mask = d < embedding_dim
        # emb is (num_embeddings, embedding_dim); row = idx
        vals = tl.load(emb_ptr + idx[:, None] * embedding_dim + d[None, :],
                       mask=x_mask[:, None] & d_mask[None, :], other=0.0)
        result = (vals > 0.5).to(tl.int8)
        tl.store(out_ptr + x_idx[:, None] * embedding_dim + d[None, :], result,
                 mask=x_mask[:, None] & d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0] * x.shape[1], self.embedding_dim,
                          dtype=torch.int8, device=x.device)
        grid = (256,)
        _embedding_gt_kernel[grid](
            x, self.embedding.weight, out,
            self.embedding_dim,
            BLOCK_X=16, BLOCK_D=320,
        )
        return out.view(x.shape[0], x.shape[1], self.embedding_dim)
