import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(x_ptr, w_ptr, o_ptr,
                        D0, D1, D2, TAIL, F, E, R,
                        BM: tl.constexpr, BN: tl.constexpr):
    """Elementwise F.embedding(x, W) -> sigmoid over output rows (r,e).

    x is a rank-3 (D0,D1,D2) long int id tensor; W is (V,E). Output is a
    rank-3 (D0,D1,E) tensor of dtype W.dtype. F == D0*D1*D2 (total rows),
    R == D1*D2 (stride of x flat rows). Output flat layout == (D0,D1,E), so
    row r maps to output offset r*E + e and x offset r*R + r%D2. Gather:
    out[r,e] = sigmoid(W[x[r], e]).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BM
    e0 = pid_n * BN

    rm = m0 + tl.arange(0, BM)
    re = e0 + tl.arange(0, BN)
    mm = rm < F
    mn = re < E
    msk = mm[:, None] & mn[None, :]

    # per-row scalar flat index (broadcast over e)
    rr = rm[:, None]
    xb = tl.load(x_ptr + rr * R + (rr % D2), mask=mm[:, None], other=0)
    xb = tl.broadcast_to(xb, (BM, BN))

    val = tl.load(w_ptr + xb * E + re[None, :], mask=msk, other=0.0)
    tl.store(o_ptr + rr * E + re[None, :], tl.sigmoid(val), mask=msk)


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
        F = D0 * TAIL
        R = TAIL
        out = torch.empty((D0, D1, E), device=dev, dtype=w.dtype)

        BM = 32
        BN = 32
        nmb = triton.cdiv(F, BM)
        nnb = triton.cdiv(E, BN)
        grid = (nmb, nnb)
        _emb_sigmoid_kernel[grid](xr, w, out,
                                  D0, D1, D2, TAIL, F, E, R,
                                  BM, BN)
        return out
