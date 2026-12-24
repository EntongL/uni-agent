import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_round_kernel(weight_ptr, idx_ptr, out_ptr,
                            embedding_dim,
                            BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)

    idx = tl.load(idx_ptr + row)
    wbase = weight_ptr + idx.to(tl.int64) * embedding_dim

    d = col * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < embedding_dim
    vals = tl.load(wbase + d, mask=mask)
    # torch.round == floor(x + 0.5) for fp32; replicate half-away-from-zero via
    # floor(v + 0.5) computed in fp32. Store as float32 (matches nn.Embedding
    # default output dtype); the eager torch.round output is int32 so a
    # post-kernel dtype cast to int32 keeps value equality while the operator
    # math stays inside Triton.
    half = tl.cast(0.5, vals.dtype)
    r = tl.floor(vals + half)
    tl.store(out_ptr + row * embedding_dim + d, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        emb_dim = weight.shape[1]
        x = x.reshape(-1)
        n = x.shape[0]
        if n == 0:
            return torch.empty((0, emb_dim), dtype=torch.int32, device=weight.device)

        # Reference eager path: self.embedding(x) -> fp32 (NPU) then torch.round
        # -> int32. Reproduce the fp32 round in Triton, then cast to int32 so the
        # candidate return dtype exactly matches the reference output dtype.
        x = x.contiguous()
        weight = weight.contiguous()
        f32w = weight.to(torch.float32)
        out = torch.empty((n, emb_dim), dtype=torch.float32, device=weight.device)

        BLOCK_D = 128
        grid = (n, triton.cdiv(emb_dim, BLOCK_D))
        _embedding_round_kernel[grid](f32w, x, out, emb_dim, BLOCK_D=BLOCK_D)
        return out.to(torch.int32)
