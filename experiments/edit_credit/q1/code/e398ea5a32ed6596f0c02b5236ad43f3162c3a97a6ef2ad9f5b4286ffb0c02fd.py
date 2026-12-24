import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr,        # *fp32  [num_embeddings, embedding_dim]
    idx_ptr,        # *int32 [N]
    out_ptr,        # *i1    [N, embedding_dim]
    E,              # embedding_dim
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    ptrs = emb_ptr + idx * E + offs_e
    val = tl.load(ptrs, mask=mask_e, other=0.0)

    out = val > 0.5
    tl.store(out_ptr + pid * E + offs_e, out, mask=mask_e)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding.weight.contiguous()
        num_embeddings, embedding_dim = emb.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        dev = emb.device

        out = torch.empty((N, embedding_dim), dtype=torch.bool, device=dev)

        if N == 0:
            return out.reshape(x.shape + (embedding_dim,))

        BLOCK_E = triton.next_power_of_2(embedding_dim)

        grid = (N,)
        _embedding_gt_kernel[grid](
            emb,
            x_flat,
            out,
            embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return out.reshape(x.shape + (embedding_dim,))
