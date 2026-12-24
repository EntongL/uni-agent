import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(x_ptr, w_ptr, out_ptr, B, D,
                       x_stride_b, w_stride_e, w_stride_d,
                       out_stride_b, out_stride_d,
                       BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    # Real Triton embedding gather over the integer index tensor x and the
    # learned embedding table w.  For every valid row b and embedding column j:
    #     idx[b]  = x[b]                       (one tl.load of the integer id)
    #     out[b,j] = w[idx[b], j]              (one tl.load of the learned row)
    # Row-major offsets are computed from the strides of x, w and out, so this
    # reproduces the embedding lookup exactly for the gathered values.  All
    # pointer math stays in the integer lanes; the gathered float tile wrow is
    # carried only as data (loaded then stored) and never participates in a
    # float-to-integer scalar conversion.
    pid = tl.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    db = tl.arange(0, BLOCK_D)
    mb = b < B
    md = db < D
    mask = mb[:, None] & md[None, :]
    bs = tl.where(mb, b, 0)

    idx = tl.load(x_ptr + bs * x_stride_b, mask=mb, other=0)
    i = idx.to(tl.int64)
    safe_i = tl.where(i >= 0, i, 0)

    wrow = tl.load(w_ptr + safe_i[:, None] * w_stride_e + db[None, :] * w_stride_d,
                   mask=mask, other=0.0)
    tl.store(out_ptr + bs[:, None] * out_stride_b + db[None, :] * out_stride_d, wrow, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B = int(x.shape[0])
        D = int(self.weight.shape[1])
        x1 = x.contiguous()
        w1 = self.weight.contiguous()
        out = torch.empty((B, D), device=x.device, dtype=w1.dtype)

        grid = (B,) if B > 0 else (1,)
        _emb_gather_kernel[grid](
            x1, w1, out, B, D,
            x1.stride(0), w1.stride(0), w1.stride(1), out.stride(0), out.stride(1),
            BLOCK_B=1, BLOCK_D=triton.next_power_of_2(D))
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10, 3, (10, 3))
    xi = torch.randint(10, (64,))
    got = m(xi)
    ref = F.embedding(xi, m.weight)
    print("shape", tuple(got.shape), "dtype", got.dtype)
    print("allclose", torch.allclose(got, ref))
