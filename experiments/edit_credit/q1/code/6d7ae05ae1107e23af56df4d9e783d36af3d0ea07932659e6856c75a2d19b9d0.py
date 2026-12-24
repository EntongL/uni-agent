import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_emb_kernel(W_ptr, b_ptr, out_ptr,
                        num_classes, embedding_dim,
                        BLOCK_E: tl.constexpr):
    # pid_c indexes the one-hot row (class). out[c, j] = ReLU(W[j, c] + b[j])
    pid_c = tl.program_id(0)
    j = tl.arange(0, BLOCK_E)
    jmask = j < embedding_dim
    w = tl.load(W_ptr + j * num_classes + pid_c, mask=jmask, other=0.0)
    b = tl.load(b_ptr + j, mask=jmask, other=0.0)
    val = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + pid_c * embedding_dim + j, val, mask=jmask)


@triton.jit
def _gather_kernel(emb_ptr, idx_ptr, out_ptr,
                   embedding_dim,
                   BLOCK_B: tl.constexpr, BLOCK_E: tl.constexpr):
    # out[i, j] = emb[idx[i], j]
    pid_i = tl.program_id(0)
    i = pid_i * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + i)
    j = tl.arange(0, BLOCK_E)
    jmask = j < embedding_dim
    ptr = emb_ptr + idx[:, None] * embedding_dim + j[None, :]
    val = tl.load(ptr, mask=jmask[None, :], other=0.0)
    tl.store(out_ptr + i[:, None] * embedding_dim + j[None, :], val, mask=jmask[None, :])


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

        emb = torch.empty((C, E), dtype=torch.float32, device=x.device)
        _one_hot_emb_kernel[(C,)](W, b, emb, C, E,
                                  BLOCK_E=triton.next_power_of_2(E))

        out = torch.empty((batch, E), dtype=torch.float32, device=x.device)
        BLOCK_E = triton.next_power_of_2(E)
        BLOCK_B = triton.next_power_of_2(batch)
        _gather_kernel[(triton.cdiv(batch, BLOCK_B),)](emb, idx, out, E,
                                                       BLOCK_B=BLOCK_B, BLOCK_E=BLOCK_E)
        return out
