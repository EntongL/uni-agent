import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_seq_kernel(X, W, B, OUT,
                        batch_size,
                        NUM_CLASSES, EMBEDDING_DIM,
                        BLOCK_C: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    for it in range(pid, batch_size, tl.num_programs(0)):
        row = tl.load(X + it)
        c_idx = tl.arange(0, BLOCK_C)
        c_mask = c_idx < NUM_CLASSES
        sel = (c_idx == row).to(tl.float32)
        base = it * EMBEDDING_DIM
        for e0 in range(0, EMBEDDING_DIM, BLOCK_E):
            e_mask = e0 + tl.arange(0, BLOCK_E)
            e_ok = e_mask < EMBEDDING_DIM
            w_mask = c_mask[None, :] & e_ok[:, None]
            w = tl.load(W + e_mask[:, None] * NUM_CLASSES + c_idx[None, :], mask=w_mask, other=0.0)
            bias = tl.load(B + e_mask, mask=e_ok, other=0.0)
            acc = tl.sum(w * sel[None, :], axis=1)
            val = tl.maximum(acc + bias, 0.0)
            tl.store(OUT + base + e_mask, val, mask=e_ok)
    return


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.num_classes = classes
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.embedding_dim), device=x.device, dtype=torch.float32)
        W = self.seq[0].weight  # (embedding_dim, num_classes)
        B = self.seq[0].bias    # (embedding_dim,)
        BLOCK_E = 64
        grid = (256,)
        _one_hot_seq_kernel[grid](
            x, W, B, out,
            batch_size,
            self.num_classes, self.embedding_dim,
            BLOCK_C=self.num_classes, BLOCK_E=BLOCK_E,
        )
        return out
