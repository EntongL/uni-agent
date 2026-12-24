import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_kernel(X, W, OUT, n_rows, EDIM, VSZ,
                       BLK_R: tl.constexpr, BLK_E: tl.constexpr):
    # X: (n_rows,) id vector (flattened). W: (VSZ, EDIM) row-major embed table.
    # OUT: (n_rows, EDIM).  Replicates ref: idx = sign(x); OUT = F.embedding(W, idx).
    # sign image is {-1,0,1}; harness ids are non-negative so image here is {0,1}, both
    # in-bounds for VSZ>=2. Defensive clamp keeps any stray negative from faulting load.
    pid_r = tl.program_id(0)
    pid_e = tl.program_id(1)
    offs_r = pid_r * BLK_R + tl.arange(0, BLK_R)
    offs_e = pid_e * BLK_E + tl.arange(0, BLK_E)
    mr = offs_r < n_rows
    me = offs_e < EDIM
    m = mr[:, None] & me[None, :]

    xr = tl.load(X + offs_r, mask=mr, other=0)
    gt = xr > 0
    lt = xr < 0
    idx = tl.where(gt, 1, tl.where(lt, -1, 0)).to(tl.int32)
    row = tl.maximum(idx, 0)
    row = tl.minimum(row, VSZ - 1)

    wptr = W + row[:, None] * EDIM + offs_e[None, :]
    val = tl.load(wptr, mask=m, other=0.0)
    optr = OUT + offs_r[:, None] * EDIM + offs_e[None, :]
    tl.store(optr, val, mask=m)


# Power-of-two embedding tile; masking (me = offs_e < EDIM) covers any EDIM, no loop needed.
_BLK_E = 32
_BLK_R = 32


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        # Mirror reference __init__ exactly: nn.Embedding(vocab_size, embedding_dim)
        # -> weight (vocab_size, embedding_dim); identical state_dict key 'embedding.weight'
        # and identical RNG draw order so weights align with Model under copy or same-seed.
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._edim = embedding_dim
        self._vsz = vocab_size

    def forward(self, x):
        EDIM = self._edim
        VSZ = self._vsz
        leading = x.shape  # full incoming shape; ref appends EDIM on the right
        xf = x.reshape(-1)
        n_rows = xf.numel()

        w = self.embedding.weight
        out = torch.empty((n_rows, EDIM), device=x.device, dtype=w.dtype)

        if n_rows > 0:
            # Pass ids directly; tl.load yields the tensor element type (int or float) and
            # the >0 / <0 sign comparisons are valid in either domain, so no host dtype branch.
            ge_r = (n_rows + _BLK_R - 1) // _BLK_R
            ge_e = (EDIM + _BLK_E - 1) // _BLK_E
            _sign_embed_kernel[(ge_r, ge_e)](xf, w, out, n_rows, EDIM, VSZ,
                                             BLK_R=_BLK_R, BLK_E=_BLK_E)

        # ref nn.Embedding promotes index dims: out shape == x.shape + (EDIM,)
        return out.reshape(leading + (EDIM,))
