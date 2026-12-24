import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(W_ptr, b_ptr, idx_ptr, out_ptr,
                          num_classes, embedding_dim,
                          BLOCK_E: tl.constexpr):
    # Fused one-hot -> Linear -> ReLU -> gather, launched once.
    # out[i, j] = ReLU(W[j, idx[i]] + b[j])  for each row i.
    i = tl.program_id(0)
    c = tl.load(idx_ptr + i)
    j = tl.arange(0, BLOCK_E)
    jmask = j < embedding_dim
    w = tl.load(W_ptr + j * num_classes + c, mask=jmask, other=0.0)
    b = tl.load(b_ptr + j, mask=jmask, other=0.0)
    val = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + i * embedding_dim + j, val, mask=jmask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        W = self.seq[0].weight  # (E, C)
        b = self.seq[0].bias    # (E,)
        idx = x
        batch = idx.shape[0]
        E = self.embedding_dim
        C = self.classes

        out = torch.empty((batch, E), dtype=torch.float32, device=x.device)
        _one_hot_embed_kernel[(batch,)](W, b, idx, out, C, E,
                                        BLOCK_E=triton.next_power_of_2(E))
        return out
