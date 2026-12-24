import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_logical_or_kernel(
    weight_ptr,        # *f32  [vocab_size, E]
    ix_ptr,            # *i64  [N]
    iy_ptr,            # *i64  [N]
    out_ptr,           # *i1   [N, E]
    N,                 # number of rows (positions)
    E,                 # embedding_dim
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)

    mask_n = offs_n < N
    mask_e = offs_e < E
    mask2d = mask_n[:, None] & mask_e[None, :]

    ix = tl.load(ix_ptr + offs_n, mask=mask_n, other=0)
    iy = tl.load(iy_ptr + offs_n, mask=mask_n, other=0)

    # weight[row, col] at base row*E + col
    base_x = ix[:, None] * E + offs_e[None, :]
    base_y = iy[:, None] * E + offs_e[None, :]

    vx = tl.load(weight_ptr + base_x, mask=mask2d, other=0.0)
    vy = tl.load(weight_ptr + base_y, mask=mask2d, other=0.0)

    res = (vx != 0.0) | (vy != 0.0)

    out_off = offs_n[:, None] * E + offs_e[None, :]
    tl.store(out_ptr + out_off, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        # Match reference parameter shape/dtype so nn.Embedding weights line up.
        self.register_buffer(
            "weight",
            torch.empty(vocab_size, embedding_dim, dtype=torch.float32),
        )
        # keep an actual nn.Embedding to mirror reference init semantics if needed
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x, y):
        # Use the reference-style embedding weight for parity with Model init.
        weight = self.embedding.weight
        N = x.shape[0]
        E = self.embedding_dim

        out = torch.empty((N, E), dtype=torch.bool, device=x.device)

        BLOCK_N = 1
        BLOCK_E = max(16, triton.next_power_of_2(E))

        grid = (N, triton.cdiv(E, BLOCK_E))
        _embed_logical_or_kernel[grid](
            weight, x, y, out,
            N, E,
            BLOCK_N=BLOCK_N,
            BLOCK_E=BLOCK_E,
        )
        return out
