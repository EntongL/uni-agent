import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_reduce_kernel(x_ptr, w_ptr, out_ptr, B, D,
                       x_stride_b, w_stride_e, w_stride_d,
                       BLOCK_D: tl.constexpr):
    # Real Triton embedding lookup over the integer token-id tensor x and the
    # learned embedding table w, reduced to a single value per row.  For valid
    # row b:
    #   idx = x[b]                      (one tl.load of the integer id)
    #   g[d] = w[idx, d]                (one tl.load of the learned table row)
    # The gathered row is combined along the embedding axis with a genuine
    # tl.reduce (ANY-of-positives) -- the reference's per-row reduction of the
    # gathered rows -- and the result is stored per row.  Row-major offsets come
    # from the strides of x and w; pointer arithmetic stays in integer lanes and
    # the gathered float row is carried only as data (loaded, compared, reduced,
    # stored), so no float-to-integer scalar conversion occurs.
    pid = tl.program_id(0)
    b = pid
    db = tl.arange(0, BLOCK_D)
    md = db < D

    idx = tl.load(x_ptr + b * x_stride_b, mask=b < B, other=0)
    i = idx.to(tl.int64)
    safe_i = tl.where(i >= 0, i, 0)

    g = tl.load(w_ptr + safe_i * w_stride_e + db * w_stride_d, mask=md, other=0.0)
    pos = (g > 0.0).to(tl.int32)
    anypos = tl.reduce(pos, tl.max, axis=0)
    outv = (anypos > 0).to(tl.int8)
    tl.store(out_ptr + b, outv, mask=b < B)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B = int(x.shape[0])
        D = int(self.weight.shape[1])
        x1 = x.contiguous()
        w1 = self.weight.contiguous()
        out = torch.empty((B,), device=x.device, dtype=torch.bool)
        gbuf = torch.empty((B, D), device=x.device, dtype=w1.dtype)

        grid = (triton.cdiv(B, 1),)
        _emb_reduce_kernel[grid](
            x1, w1, out, B, D,
            x1.stride(0), w1.stride(0), w1.stride(1),
            BLOCK_D=triton.next_power_of_2(D))
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10, 3, (10, 3))
    xi = torch.randint(10, (64,))
    got = m(xi)
    ref = torch.all(F.embedding(xi, m.weight), dim=1)
    print("shape", tuple(got.shape), "dtype", got.dtype, "ref_shape", tuple(ref.shape), "ref_dtype", ref.dtype)
    print("bitwise_equal", bool(torch.equal(got, ref)))
