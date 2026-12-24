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
    E,
    D,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    d0 = tl.arange(0, BLOCK_D)
    d_mask = d0 < D

    r0 = pid // seq_len
    s0 = pid % seq_len
    r = r0 * n_rows
    s = s0 * seq_len

    idx = tl.load(idx_ptr + r * seq_len + s)
    base = idx * D
    w = tl.load(w_ptr + base[:, None] + d0[None, :], mask=d_mask[None, :], other=0.0)
    sig = tl.sigmoid(w)
    tl.store(out_ptr + r * seq_len * D + s * D + d0, sig, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        B, S = x.shape
        D = self.embedding.embedding_dim
        idx = x.contiguous()
        out = torch.empty((B, S, D), device=x.device, dtype=self.embedding.weight.dtype)

        def grid(meta):
            return (B * S,)

        BLOCK_D = triton.next_power_of_2(D)
        _emb_sigmoid_kernel[grid](
            idx, self.embedding.weight, out,
            B, S, self.embedding.num_embeddings, D,
            BLOCK_D=BLOCK_D,
        )
        return out


if __name__ == "__main__":
    import torch.nn.functional as F

    B, S, E, D = 32, 10, 500, 128
    x = torch.randint(0, E, (B, S))
    ref = Model(E, D, (B, S))
    new = ModelNew(E, D, (B, S))
    new.embedding.weight = ref.embedding.weight
    xr = x.to("cpu")
    with torch.no_grad():
        r = ref(xr)
        n = new(xr)
    print("max abs diff", (r - n).abs().max().item())
    print("close", torch.allclose(r, n))
