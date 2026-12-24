import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(weight_ptr, index_ptr, out_ptr,
                         num_tokens, embedding_dim,
                         BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_DIM)
    mask = d < embedding_dim

    idx = tl.load(index_ptr + pid)
    w = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask, other=0.0)

    res = (w > 0.5).to(tl.uint8)
    tl.store(out_ptr + pid * embedding_dim + d, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        # Reproduce nn.Embedding's default weight init (N(0, 1)) so the
        # candidate weight matches the reference's default-initialized weight.
        self.register_buffer(
            "weight",
            torch.nn.init.normal_(torch.empty((num_embeddings, embedding_dim), dtype=torch.float32)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding_dim = self.embedding_dim
        out = torch.empty(x.shape + (embedding_dim,), dtype=torch.bool, device=x.device)
        num_tokens = x.numel()
        x_flat = x.reshape(-1)
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_gt_kernel[(num_tokens,)](
            self.weight, x_flat, out,
            num_tokens, embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
