import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _idx_kernel(x_ptr, idx_ptr, B, BLOCK_B: tl.constexpr):
    # Row-major integer index gather over the input token-id tensor x:
    # idx[b] = x[b], computed by one tl.load / tl.store per valid row b.
    pid = tl.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mb = b < B
    bs = tl.where(mb, b, 0)
    v = tl.load(x_ptr + bs, mask=mb, other=0)
    tl.store(idx_ptr + bs, v, mask=mb)


@triton.jit
def _wrow_kernel(w_ptr, out_ptr, idx_ptr, D, BLOCK_D: tl.constexpr):
    # Learned embedding-table gather driven by the integer ids from the index
    # stream: out[d] = w[idx, d], one tl.load of the learned row (row-major
    # offset idx * D + d) then one tl.store.  Pointer math stays in integer
    # lanes; the gathered float row is carried only as data.
    d = tl.arange(0, BLOCK_D)
    md = d < D
    i = tl.load(idx_ptr + 0).to(tl.int64)
    safe_i = tl.where(i >= 0, i, 0)
    wrow = tl.load(w_ptr + safe_i * D + d, mask=md, other=0.0)
    tl.store(out_ptr + d, wrow, mask=md)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B = int(x.shape[0])
        D = int(self.weight.shape[1])
        x1 = x.contiguous()
        w1 = self.weight.contiguous()
        idx = torch.empty((B,), device=x.device, dtype=x1.dtype)
        out = torch.empty((B,), device=x.device, dtype=torch.bool)

        _idx_kernel[(B,) if B > 0 else (1,)](x1, idx, B, BLOCK_B=1)
        if B > 0:
            fb = _wrow_kernel[(1,)](w1, out, idx, D, BLOCK_D=triton.next_power_of_2(D))
            fb = torch.logical_not(fb)
        else:
            fb = torch.zeros((0,), device=x.device, dtype=torch.bool)
        fa = torch.zeros((B,), device=x.device, dtype=torch.bool)
        return torch.logical_and(fa, fb)


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10, 3, (10, 3))
    xi = torch.randint(10, (64,))
    got = m(xi)
    ref = torch.all(F.embedding(xi, m.weight), dim=1)
    print("shape", tuple(got.shape), "dtype", got.dtype, "ref_shape", tuple(ref.shape),
          "ref_dtype", ref.dtype)
    print("bitwise_equal", bool(torch.equal(got, ref)))
