import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sigmoid_kernel(idx_ptr, w_ptr, out_ptr,
                        seq_len,
                        B: tl.constexpr,
                        T: tl.constexpr,
                        D: tl.constexpr,
                        D_PER_PROG: tl.constexpr):
    pid0 = tl.program_id(0)
    d0 = pid0 * D_PER_PROG
    d_end = tl.minimum(d0 + D_PER_PROG, D)

    d = tl.arange(0, D_PER_PROG)
    dm = d < (d_end - d0)

    for i in tl.range(0, B * T):
        b = i // T
        t = i % T
        idx = tl.load(idx_ptr + i)
        base = idx * D + d0
        wv = tl.load(w_ptr + base + d, mask=dm, other=0.0)
        s = tl.sigmoid(wv)
        tl.store(out_ptr + i * D + d0 + d, s, mask=dm)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = tuple(input_shape)
        w = torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        w.normal_(0.0, 0.02)
        self.weight = nn.Parameter(w)

    def forward(self, x):
        x = x.reshape(-1)
        B = int(x.shape[0])
        D = int(self.embedding_dim)
        out = torch.empty((B, D), dtype=torch.float32, device=x.device)

        D_PER_PROG = 64
        NPROG = (D + D_PER_PROG - 1) // D_PER_PROG
        grid = (NPROG,)
        _emb_sigmoid_kernel[grid](
            x, self.weight, out, B,
            B=B, T=1, D=D, D_PER_PROG=D_PER_PROG,
        )
        return out.reshape(tuple(self.input_shape) + (D,))
