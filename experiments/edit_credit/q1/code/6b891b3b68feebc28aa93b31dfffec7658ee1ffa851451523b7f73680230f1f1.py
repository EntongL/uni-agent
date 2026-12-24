import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_pad_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    L,
    D,
    P0,
    P1,
    pad_val,
    BLOCK_D: tl.constexpr,
):
    """Fused embedding lookup + ConstantPad1d((P0, P1), pad_val).

    out shape: (L, D, P0 + L + P1).  For each output position p:
      p < P0            -> pad_val
      P0 <= p < P0+L    -> emb[idx[p - P0], d]
      p >= P0+L         -> pad_val
    """
    p = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    dmask = d < D

    if p < P0:
        val = tl.full((BLOCK_D,), pad_val, dtype=emb_ptr.dtype.element_ty)
    elif p < P0 + L:
        i = p - P0
        idx = tl.load(idx_ptr + i)
        val = tl.load(emb_ptr + idx * D + d, mask=dmask, other=0.0)
    else:
        val = tl.full((BLOCK_D,), pad_val, dtype=emb_ptr.dtype.element_ty)

    out_ptr = out_ptr + p * D
    tl.store(out_ptr + d, val, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_size = tuple(int(v) for v in padding_size)
        self.padding_value = float(padding_value)
        self.emb = nn.Parameter(
            torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> list:
        x = x.contiguous()
        L = x.shape[0]
        D = self.embedding_dim
        P0, P1 = self.padding_size
        out = torch.empty((L, D, P0 + L + P1), dtype=self.emb.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _embed_pad_kernel[(P0 + L + P1,)](
            self.emb,
            x,
            out,
            L,
            D,
            P0,
            P1,
            self.padding_value,
            BLOCK_D=BLOCK_D,
        )
        return [self.emb, out]
