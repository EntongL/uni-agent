import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_rsqrt_sum_kernel(
    x_ptr, weight_ptr, out_ptr,
    num_embeddings, embedding_dim,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    d = tl.arange(0, BLOCK_D)
    w = tl.load(weight_ptr + idx * embedding_dim + d)
    s = tl.sum(w * w)
    out = w * tl.rsqrt(s + 1e-9)
    tl.store(out_ptr + row * embedding_dim + d, out)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weight",
            torch.randn(num_embeddings, embedding_dim) * 0.02,
        )

    def forward(self, x):
        out = torch.empty(
            x.shape + (self.embedding_dim,),
            dtype=self.weight.dtype, device=x.device,
        )
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_rsqrt_sum_kernel[(x.numel(),)](
            x, self.weight, out,
            self.num_embeddings, self.embedding_dim,
            BLOCK_D=BLOCK_D,
        )
        return out
