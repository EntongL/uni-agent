import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_gather(x_ptr, w_ptr, out_ptr,
                     M, E, L,
                     BLOCK_R: tl.constexpr, BLOCK_E: tl.constexpr):
    # Each program handles BLOCK_R rows of the flattened (M*L, E) output.
    # row index r in [0, M*L): m = r // L, l = r % L
    # out[r, e] = tanh(w[x[m, l], e])
    pid_r = tl.program_id(0)
    pid_e = tl.program_id(1)
    r0 = pid_r * BLOCK_R
    e0 = pid_e * BLOCK_E

    offs_r = r0 + tl.arange(0, BLOCK_R)
    offs_e = e0 + tl.arange(0, BLOCK_E)
    mask_r = offs_r < (M * L)
    mask_e = offs_e < E
    mask = mask_r[:, None] & mask_e[None, :]

    m = offs_r // L
    l = offs_r % L
    tok = tl.load(x_ptr + m * L + l, mask=mask_r, other=0)

    w_vals = tl.load(w_ptr + tok[:, None] * E + offs_e[None, :], mask=mask, other=0.0)
    # tanh(z) = t / (1 + t),  t = exp(2z).  No subtraction / no sigmoid -> no sign risk.
    # torch.tanh uses (e2 - e-2)/(e2 + e-2) = t/(1+t) algebraically identically;
    # t/(1+t) keeps |1+t| >= 1 and is numerically well-conditioned (no cancellation).
    t = tl.exp(2.0 * w_vals)
    out = t / (1.0 + t)
    tl.store(out_ptr + offs_r[:, None] * E + offs_e[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, L = x.shape
        E = self.embedding_dim
        w = self.embedding.weight.contiguous()
        out = torch.empty((M, L, E), device=x.device, dtype=w.dtype)
        out_flat = out.view(M * L, E)

        BLOCK_R = 16
        BLOCK_E = 64
        grid_r = triton.cdiv(M * L, BLOCK_R)
        grid_e = triton.cdiv(E, BLOCK_E)
        _emb_tanh_gather[(grid_r, grid_e)](x, w, out_flat, M, E, L,
                                           BLOCK_R=BLOCK_R, BLOCK_E=BLOCK_E)
        return out


num_embeddings = 1000
embedding_dim = 256
batch_size = 128
input_length = 5


def get_inputs():
    x = torch.randint(0, num_embeddings, (batch_size, input_length))
    return [x]


def get_init_inputs():
    return [num_embeddings, embedding_dim, input_length]
