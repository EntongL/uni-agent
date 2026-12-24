import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(idx_ptr, emb_ptr, out_ptr,
                        D,
                        BLK: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, BLK)
    dmask = d < D
    e = tl.load(idx_ptr + pid)
    vals = tl.load(emb_ptr + e * D + d, mask=dmask)
    out = tl.sigmoid(vals)
    tl.store(out_ptr + pid * D + d, out, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        emb_w = self.embedding.weight.contiguous()
        D = self.embedding.embedding_dim
        M = x.numel()
        idx_flat = x.view(-1)
        out = torch.empty((M, D), device=x.device, dtype=emb_w.dtype)

        grid = (M,)
        _emb_sigmoid_kernel[grid](idx_flat, emb_w, out,
                                  D,
                                  BLK=triton.next_power_of_2(D))
        return out.view(x.shape + (D,))
