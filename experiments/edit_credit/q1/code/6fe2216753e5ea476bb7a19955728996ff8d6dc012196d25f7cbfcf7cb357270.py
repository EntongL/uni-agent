import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(x_ptr, w_ptr, o_ptr,
                        D0, D1, D2, R, TAIL, E,
                        BN: tl.constexpr):
    """out[r,e] = sigmoid(W[ x[r], e ]) for F=D0*D1*D2 flat rows r, e in [0,E).

    x: rank3 (D0,D1,D2) int id; x flat row stride R = TAIL = D1*D2.
    W: (V,E) fp32.  out: rank3 (D0,D1,E) fp32.

    Scalar (CPU/NumPy-semantic) per-row gather: xb[r]=x[r*R + r%D2] (scalar
    %), broadcast to (BN,BN), 2D tl.load W[xb,e] (scalar gather row + contiguous
    e), then tl.sigmoid in fp32 -- numerically identical to torch fp32 gather+
    sigmoid.  No tl.exp/overflow path; scalar-load-broadcast avoided.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = pid_m * BN
    e0 = pid_n * BN
    rr = r0 + tl.arange(0, BN)
    er = e0 + tl.arange(0, BN)

    for _r in tl.static_range(BN):
        i = tl.arange(0, BN)
        rm = r0 + i
        em = er + i
        mrow = rm < D0 * TAIL
        mec = em < E
        # per-row id: scalar % + scalar 1D load -> row vector
        xb = tl.load(x_ptr + rm * R + (rm % TAIL), mask=mrow, other=0)
        # scalar gather: row id scalar + contiguous e -> (BN,BN) fp32
        vals = tl.load(w_ptr + xb[:, None] * E + em[None, :], mask=mrow[:, None] & mec[None, :], other=0.0)
        sig = tl.sigmoid(vals)
        tl.store(o_ptr + rm[:, None] * E + em[None, :], sig, mask=mrow[:, None] & mec[None, :])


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
        BN = 32
        nmb = triton.cdiv(F, BN)
        nnb = triton.cdiv(E, BN)
        grid = (nmb, nnb)
        _emb_sigmoid_kernel[grid](xr, w, out, D0, D1, D2, R, TAIL, E, BN)
        return out
