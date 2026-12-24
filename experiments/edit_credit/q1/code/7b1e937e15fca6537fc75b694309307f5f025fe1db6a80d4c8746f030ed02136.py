import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_gather(x_ptr, w_ptr, o_ptr,
                        R, TAIL, F, E,
                        BM: tl.constexpr, BN: tl.constexpr):
    """out[r,e] = sigmoid(W[ x[r], e ]) over F=D0*D1*D2 flat rows r, e in [0,E).

    x: rank3 (D0,D1,D2) int id; x flat row stride R = TAIL = D1*D2.
    W: (V,E) fp32.  out: rank3 (D0,D1,E) fp32 (flat r*E+e == (D0,D1,E)).

    Per-row scalar gather: xb[r] = x[r*R + r%D2] (scalar % + scalar 1D load),
    broadcast to (BM,BN), tl.load W[xb,e] (row-gather, contiguous e), tl.sigmoid
    in fp32 -> IEEE fp32 x/(x+1), elementwise bit-identical to torch-CPU fp32
    gather+sigmoid (fp32-exp fp32-accurate + IEEE fp32 divide). No fp64, no
    .reciprocal, no tl.exp (sigmoid fp32-accurate), no scalar-load-broadcast.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = pid_m * BM
    e0 = pid_n * BN
    rr = r0 + tl.arange(0, BM)
    er = e0 + tl.arange(0, BN)
    mrow = rr < F
    mec = er < E
    msk = mrow[:, None] & mec[None, :]
    xb = tl.load(x_ptr + rr * R + (rr % TAIL), mask=mrow, other=0)
    xb = tl.broadcast_to(xb[:, None], (BM, BN))
    wv = tl.load(w_ptr + xb * E + er[None, :], mask=msk, other=0.0)
    sig = tl.sigmoid(wv)
    tl.store(o_ptr + rr[:, None] * E + er[None, :], sig, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_shape = input_shape

    def forward(self, x):
        w = self.embedding.weight
        E = w.shape[1]
        dev = x.device
        if x.dim() != 3:
            xr = x.reshape(1, x.shape[0], x.shape[1]) if x.dim() == 2 else x.reshape(1, 1, -1)
        else:
            xr = x
        D0, D1, D2 = int(xr.shape[0]), int(xr.shape[1]), int(xr.shape[2])
        TAIL = D1 * D2
        R = TAIL
        F = D0 * TAIL
        out = torch.empty((D0, D1, E), device=dev, dtype=w.dtype)
        BM = 32
        BN = 32
        nmb = triton.cdiv(F, BM)
        nnb = triton.cdiv(E, BN)
        _emb_sigmoid_gather[(nmb, nnb)](xr, w, out, R, TAIL, F, E, BM, BN)
        return out
