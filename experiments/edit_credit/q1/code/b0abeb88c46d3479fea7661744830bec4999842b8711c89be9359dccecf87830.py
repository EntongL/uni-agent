import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_rsqrt_sum_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    seq_len,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.program_id(1)
    idx = tl.load(idx_ptr + row * seq_len + token)
    offs = tl.arange(0, BLOCK_D)
    base = idx.to(tl.int64) * embedding_dim + offs
    x = tl.load(weight_ptr + base)
    s = tl.sum(x * x)
    y = x * tl.rsqrt(s + 1e-9)
    tl.store(out_ptr + (row * seq_len + token) * embedding_dim + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self._weight_cpu = torch.randn(
            num_embeddings, embedding_dim, dtype=torch.float32
        )

    def forward(self, x):
        weight = self._weight_cpu.to(x.device)
        out = torch.empty(
            x.shape[0], x.shape[1], self.embedding_dim,
            dtype=torch.float32, device=x.device,
        )
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        grid = (x.shape[0], x.shape[1])
        _embedding_rsqrt_sum_kernel[grid](
            x,
            weight,
            out,
            x.shape[1],
            self.embedding_dim,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out
