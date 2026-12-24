import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr,        # *fp32  [num_embeddings, embedding_dim]
    idx_ptr,        # *int32 [N]
    out_ptr,        # *i1    [N]
    N,              # total number of token positions
    E,              # embedding_dim
    NUM_EMB,        # num_embeddings
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    idx = tl.load(idx_ptr + offs_n, mask=mask_n, other=0)

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    # gather rows: [BLOCK_N, BLOCK_E]
    ptrs = emb_ptr + idx[:, None] * E + offs_e[None, :]
    mask = mask_n[:, None] & mask_e[None, :]
    val = tl.load(ptrs, mask=mask, other=0.0)

    out = val > 0.5
    tl.store(out_ptr + offs_n * E + offs_e, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding.weight
        if emb.dim() != 2:
            emb = emb.reshape(-1, self.embedding.weight.shape[-1])
        emb = emb.contiguous()

        num_embeddings, embedding_dim = emb.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        dev = emb.device

        out = torch.empty(
            (N, embedding_dim), dtype=torch.bool, device=dev
        )

        if N == 0:
            return out.reshape(x.shape + (embedding_dim,))

        BLOCK_N = 32
        BLOCK_E = triton.next_power_of_2(embedding_dim)

        grid = (triton.cdiv(N, BLOCK_N),)
        _embedding_gt_kernel[grid](
            emb,
            x_flat,
            out,
            N,
            embedding_dim,
            num_embeddings,
            BLOCK_N=BLOCK_N,
            BLOCK_E=BLOCK_E,
        )
        return out.reshape(x.shape + (embedding_dim,))
