import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    weight_ptr,          # *fp32  [num_embeddings, embedding_dim]
    indices_ptr,         # *i64   [N]  (flattened token ids)
    out_ptr,             # *u8    [N, embedding_dim]  (bool packed as uint8)
    N,
    D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return

    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    val = tl.load(weight_ptr + idx * D + cols, mask=mask)
    out = (val > 0.5).to(tl.uint8)
    tl.store(out_ptr + row * D + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        device = x.device
        D = weight.shape[1]

        orig_shape = x.shape
        idx = x.reshape(-1).to(torch.int64)
        N = idx.numel()

        out_u8 = torch.empty(N, D, device=device, dtype=torch.uint8)

        BLOCK_D = triton.next_power_of_2(D)
        grid = (N,)
        _embedding_gt_kernel[grid](weight, idx, out_u8, N, D, BLOCK_D=BLOCK_D)

        return out_u8.to(torch.bool).reshape(orig_shape + (D,))
