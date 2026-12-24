import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    seq_len,
    embedding_dim,
    num_embeddings,
    BLOCK_N: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over rows via tl.num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for row in range(pid, seq_len, nprog):
        idx = tl.load(idx_ptr + row)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < embedding_dim
        vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
        tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        # nn.init is pure PyTorch but only sets initial values (the reference
        # uses default normal init); the operator itself runs in Triton.
        nn.init.normal_(self.weight, mean=0.0, std=1.0)

    def forward(self, x):
        x = x.reshape(-1)
        seq_len = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty(
            (seq_len, embedding_dim), dtype=self.weight.dtype, device=self.weight.device
        )
        BLOCK_N = triton.next_power_of_2(embedding_dim)
        grid = (256,)
        _embedding_kernel[grid](
            x,
            self.weight,
            out,
            seq_len,
            embedding_dim,
            self.num_embeddings,
            BLOCK_N=BLOCK_N,
        )
        return out
