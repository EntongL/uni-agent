import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_gather_row(
    x_ptr,          # flattened sign-source indices, shape (N,)
    w_ptr,          # embedding weight, shape (V, D), row-major
    out_ptr,        # output flattened, shape (N*D,), row-major per position
    D,              # feature dim = weight.shape[1]
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    xv = tl.load(x_ptr + row)
    # torch.sign semantics on the value: >0 -> 1, <0 -> -1, ==0 -> 0
    idx = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0))
    # Negative sign values are invalid embedding indices in the reference (it
    # would raise), so they never occur on valid inputs. Clamp only to keep the
    # gather in-bounds for the impossible case; identical to ref on valid data.
    sidx = tl.where(idx < 0, 0, idx)

    base_w = w_ptr + sidx * D
    base_o = out_ptr + row * D

    DB = tl.cdiv(D, BLOCK_D)
    for b in range(0, DB):
        offs = b * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        vals = tl.load(base_w + offs, mask=mask)
        tl.store(base_o + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        # Mirror the reference parameter structure exactly so state_dict keys
        # (embedding.weight) line up for harness weight sync. The actual sign +
        # gather computation is performed in Triton below.
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._vocab_size = vocab_size
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight            # (V, D)
        D = weight.shape[1]

        x_dev = x.device
        w_cont = weight.contiguous()

        # Embedding gather is per-position independent, so flatten the index
        # tensor to 1-D and reshape the output back to x.shape + (D,).
        x_flat = x.contiguous().view(-1)
        N = x_flat.numel()

        out_shape = list(x.shape) + [D]
        out = torch.empty(out_shape, device=x_dev, dtype=w_cont.dtype)
        out_flat = out.view(-1)                   # (N*D,)

        if N == 0:
            return out

        BLOCK_D = 128
        _sign_embed_gather_row[(N,)](
            x_flat, w_cont, out_flat,
            D,
            BLOCK_D=BLOCK_D,
        )
        return out
