import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(
    idx_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    seq_len,
    D,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_d = tl.program_id(1)

    rb = pid_r * BLOCK_R
    db = pid_d * BLOCK_D

    r = rb + tl.arange(0, BLOCK_R)
    d = db + tl.arange(0, BLOCK_D)

    rmask = r < n_rows
    dmask = d < D
    mask = rmask[:, None] & dmask[None, :]

    idx = tl.load(idx_ptr + r, mask=rmask, other=0)
    base = idx * D
    w = tl.load(w_ptr + base[:, None] + d[None, :], mask=mask, other=0.0)
    sig = tl.sigmoid(w)
    tl.store(out_ptr + r[:, None] * D + d[None, :], sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        B, S = x.shape
        D = self.embedding.embedding_dim
        idx = x.contiguous().reshape(-1)
        out = torch.empty((B * S, D), device=x.device, dtype=self.embedding.weight.dtype)
        n_rows = B * S

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_R = 32
        grid = (triton.cdiv(n_rows, BLOCK_R), triton.cdiv(D, BLOCK_D))
        _emb_sigmoid_kernel[grid](
            idx, self.embedding.weight, out,
            n_rows, S, D,
            BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
        )
        return out.view(B, S, D)


if __name__ == "__main__":
    B, S, E, D = 32, 10, 500, 128
    x = torch.randint(0, E, (B, S))
    ref = Model(E, D, (B, S))
    new = ModelNew(E, D, (B, S))
    new.embedding.weight = ref.embedding.weight
    with torch.no_grad():
        r = ref(x)
        n = new(x)
    print("max abs diff", (r - n).abs().max().item())
    print("close", torch.allclose(r, n))
