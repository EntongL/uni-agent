import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_tanh_kernel(X, W, Out,
                       S,  # number of rows of x (batch*input_length)
                       M,  # num_embeddings
                       D,  # embedding_dim
                       D_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(X + pid)
    offs_d = tl.arange(0, D_BLOCK)
    mask_d = offs_d < D
    ptr = W + row * D + offs_d
    w = tl.load(ptr, mask=mask_d, other=0.0).to(tl.float32)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1); exp(2x)=exp2(2x * log2(e))
    e = tl.exp2f(2.885390081777926 * w)
    t = (e - 1.0) / (e + 1.0)
    out_ptr = Out + pid * D + offs_d
    tl.store(out_ptr, t, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        D = self.embedding_dim
        S = x.numel()
        xflat = x.reshape(-1)
        out = torch.empty((S, D), dtype=weight.dtype, device=weight.device)
        D_BLOCK = triton.next_power_of_2(D)
        _embed_tanh_kernel[(S,)](
            xflat, weight, out, S, self.num_embeddings, D, D_BLOCK=D_BLOCK
        )
        return out.view(x.shape + (D,))
