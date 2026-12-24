import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_kernel(
    w_ptr,
    idx_ptr,
    out_ptr,
    max_norm,
    N,
    E,
    D,
    NE,
    BLOCK_D: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)

    mask_d = offs_d < D
    mask_e = offs_e < E

    idx = tl.load(idx_ptr + offs_e, mask=mask_e, other=0).to(tl.int32)
    row_off = idx[:, None] * D + offs_d[None, :]
    full_mask = mask_e[:, None] & mask_d[None, :]

    # gather embedding rows (fp32)
    v = tl.load(w_ptr + row_off, mask=full_mask, other=0.0)
    # torch.clip(x, max=max_norm) == min(x, max_norm); keep fp32 (no lower bound)
    v = tl.minimum(v, max_norm)

    out_off = offs_e[:, None] * D + offs_d[None, :]
    tl.store(out_ptr + out_off, v, mask=full_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)

    def forward(self, x):
        x = x.contiguous()
        w = self.embedding.weight
        D = int(self.embedding_dim)
        E = int(x.shape[-1])
        NE = int(x.numel())
        out = torch.empty(x.shape, device=x.device, dtype=w.dtype)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_E = 4
        grid = (triton.cdiv(E, BLOCK_E), triton.cdiv(D, BLOCK_D))
        _embed_clip_kernel[grid](
            w, x, out, self.max_norm, NE, E, D, NE,
            BLOCK_D=BLOCK_D, BLOCK_E=BLOCK_E,
        )
        return out
