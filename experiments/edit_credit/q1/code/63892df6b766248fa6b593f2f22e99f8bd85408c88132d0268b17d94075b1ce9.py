import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_kernel(idx_ptr, w_ptr, out_ptr, D,
                     BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // D
    col = pid % D
    base = idx_ptr + row
    j = col
    v = tl.load(base + j)
    wbase = v * D + tl.arange(0, BLOCK_D)
    w = tl.load(w_ptr + wbase)
    res = tl.tanh(w)
    tl.store(out_ptr + row * D + j, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.D = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.embedding.weight
        x = x.contiguous()
        B = x.shape[0]
        L = self.input_length
        D = self.D
        N = B * L * D
        out = torch.empty((B, L, D), dtype=w.dtype, device=w.device)
        BLOCK_D = triton.next_power_of_2(D)
        grid = (B * L * D,)
        _emb_tanh_kernel[grid](x, w, out, D, BLOCK_D=BLOCK_D)
        return out
