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

    Reference semantics:
        x = embedding(idx)            # (L, D)
        x = ConstantPad1d((P0, P1))   # pads the LAST dim -> (L, D + P0 + P1)

    For each output column c in [0, D + P0 + P1):
        c < P0            -> pad_val
        P0 <= c < P0 + D  -> emb[idx[l], c - P0]
        c >= P0 + D       -> pad_val
    """
    l = tl.program_id(0)
    c = tl.arange(0, BLOCK_D)
    cmax = D + P0 + P1
    cmask = c < cmax

    is_pad = (c < P0) | (c >= P0 + D)
    col = c - P0
    colmask = cmask & (~is_pad)

    idx = tl.load(idx_ptr + l)
    emb_val = tl.load(emb_ptr + idx * D + col, mask=colmask, other=0.0)
    val = tl.where(is_pad, pad_val, emb_val)

    tl.store(out_ptr + l * cmax + c, val, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_size = tuple(int(v) for v in padding_size)
        self.padding_value = float(padding_value)
        # dtype follows the module dtype (float32 by default, float16/bfloat16
        # after .half()/.bfloat16()) so it matches nn.Embedding's default dtype.
        self.emb = nn.Parameter(
            torch.empty(
                self.num_embeddings,
                self.embedding_dim,
                dtype=self.dtype,
                device=self.device,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        L = x.shape[0]
        D = self.embedding_dim
        P0, P1 = self.padding_size
        cmax = D + P0 + P1
        out = torch.empty((L, cmax), dtype=self.emb.dtype, device=x.device)
        BLOCK_D = triton.next_power_of_2(cmax)
        _embed_pad_kernel[(L,)](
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
        return out
