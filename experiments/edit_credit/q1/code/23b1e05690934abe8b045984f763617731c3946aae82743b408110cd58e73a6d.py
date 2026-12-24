import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_gt_kernel(
    emb_ptr,          # *f32  [N, D]  embedding weight table
    idx_ptr,          # *i32  [M]     flattened token indices
    out_ptr,          # *i1   [M, D]  boolean result
    D,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)

    d = tl.arange(0, BLOCK_D)
    mask = d < D
    row = tl.load(emb_ptr + idx * D + d, mask=mask)
    res = row > 0.5
    tl.store(out_ptr + pid * D + d, res, mask=mask)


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
        # Match nn.Embedding semantics: uniform(-1/sqrt(D), 1/sqrt(D))
        with torch.no_grad():
            self.weight.uniform_(-1.0 / embedding_dim ** 0.5, 1.0 / embedding_dim ** 0.5)
        # padding_idx row is zeroed
        if padding_idx is not None:
            self.weight[padding_idx].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        idx = x.reshape(-1).contiguous()
        M = idx.numel()
        D = self.embedding_dim
        out = torch.empty((M, D), dtype=torch.bool, device=x.device)

        BLOCK_D = triton.next_power_of_2(D)
        _embed_gt_kernel[(M,)](
            self.weight,
            idx,
            out,
            D,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out.view(orig_shape + (D,))
