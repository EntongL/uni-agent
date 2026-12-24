import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_allnz_kernel(
    IDX, W, OUT,
    emb_dim,
    E: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, E)
    dmask = d < emb_dim
    idx = tl.load(IDX + pid)
    w = tl.load(W + idx * emb_dim + d, mask=dmask, other=0.0)
    nz = (w != 0.0).to(tl.float32)
    cnt = tl.sum(nz, 0)
    tot = tl.sum(tl.where(dmask, 1.0, 0.0), 0)
    res = (cnt == tot).to(tl.float32)
    tl.store(OUT + pid, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.reshape(-1).contiguous()
        dev = x.device
        batch = x.shape[0]
        emb_dim = self.embedding_dim
        num_emb = self.num_embeddings
        w = self.weight.reshape(num_emb, emb_dim)

        E = max(1, triton.next_power_of_2(emb_dim))
        out = torch.empty((batch,), device=dev, dtype=torch.bool)

        grid = (batch,)
        _emb_allnz_kernel[grid](x, w, out, emb_dim, E=E, num_warps=1)
        return out
