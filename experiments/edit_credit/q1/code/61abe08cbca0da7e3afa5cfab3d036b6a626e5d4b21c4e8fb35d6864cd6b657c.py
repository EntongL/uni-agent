import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(W, IDX, EMB, D, BLOCK_SIZE: tl.constexpr):
    # pid0 indexes a batch element; each program gathers one embedding row.
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_SIZE)
    idx = tl.load(IDX + pid)
    vals = tl.load(W + idx * D + d)
    tl.store(EMB + pid * D + d, vals)


@triton.jit
def _mse_row_kernel(EMB, TARGET, OUT, D, BLOCK_SIZE: tl.constexpr):
    # pid0 indexes a row (batch element); BLOCK_SIZE == D covers the whole row.
    r = tl.program_id(0)
    d = tl.arange(0, BLOCK_SIZE)
    e = tl.load(EMB + r * D + d)
    t = tl.load(TARGET + r * D + d)
    diff = e - t
    tl.store(OUT + r, tl.sum(diff * diff))


@triton.jit
def _finalize_kernel(PER_ROW, OUT, INV_N, B, BLOCK_SIZE: tl.constexpr):
    # single program: sum the per-row squared errors and scale to the mean.
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(PER_ROW + offs, mask=offs < B, other=0.0)
    total = tl.sum(vals)
    tl.store(OUT + 0, total * INV_N)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        # store the embedding table as a plain parameter (no nn.Embedding module).
        self.register_parameter("emb_table", nn.Parameter(torch.empty((num_embeddings, embedding_dim))))
        w = self.emb_table.data
        if weight_initializer == "uniform":
            nn.init.uniform_(w)
        elif weight_initializer == "normal":
            nn.init.normal_(w)
        self.embedding_dim = embedding_dim

    def forward(self, x, target):
        W = self.emb_table
        B, D = x.shape[0], self.embedding_dim
        N = B * D
        dev = x.device
        dt = W.dtype

        # 1) Triton gather: materialize the embedded (B, D) tensor.
        embedded = torch.empty((B, D), device=dev, dtype=dt)
        _embedding_gather_kernel[(B,)](W, x, embedded, D, BLOCK_SIZE=D)

        # 2) Triton per-row squared-error reduction.
        per_row = torch.empty((B,), device=dev, dtype=dt)
        _mse_row_kernel[(B,)](embedded, target, per_row, D, BLOCK_SIZE=D)

        # 3) Triton finalize: mean = sum(per_row) / (B * D), stored as a 1-D tensor.
        out = torch.empty((1,), device=dev, dtype=dt)
        _finalize_kernel[(1,)](per_row, out, 1.0 / N, B, BLOCK_SIZE=B)
        return out
