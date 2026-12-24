import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_pad_kernel(
    X, Y,
    d0, d1, d2, d3,
    e0, e1, e2, e3,
    perm0, perm1, perm2, perm3,
    pad_left, pad_right,
    pad_value,
    BLOCK_SIZE: tl.constexpr,
):
    # X: contiguous (d0,d1,d2,d3). Y: contiguous (e0,e1,e2,e3).
    # Y is X transposed by a permutation of its dims, then ConstantPad1d on the
    # last dim (pad_left, pad_right).
    #   Y[i0,i1,i2,i3] = X[j0,j1,j2,j3] if pad_left <= i3 < pad_left+d3 else pad_value
    #   where j_k = i_{perm[k]} and perm[k] = the Y-dim that holds X-dim k.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)
    pid3 = tl.program_id(3)

    offs3 = pid3 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    d3_total = d3 + pad_left + pad_right

    src = offs3 - pad_left
    valid = (src >= 0) & (src < d3) & (offs3 < d3_total)

    # Y-dim index for each Y-dim position
    i0 = tl.where(e0 == 0, pid0, tl.where(e0 == 1, pid1, tl.where(e0 == 2, pid2, offs3)))
    i1 = tl.where(e1 == 0, pid0, tl.where(e1 == 1, pid1, tl.where(e1 == 2, pid2, offs3)))
    i2 = tl.where(e2 == 0, pid0, tl.where(e2 == 1, pid1, tl.where(e2 == 2, pid2, offs3)))
    i3 = tl.where(e3 == 0, pid0, tl.where(e3 == 1, pid1, tl.where(e3 == 2, pid2, offs3)))

    # X-dim index for each X-dim position (perm[k] = Y-dim holding X-dim k)
    j0 = tl.where(perm0 == 0, i0, tl.where(perm0 == 1, i1, tl.where(perm0 == 2, i2, i3)))
    j1 = tl.where(perm1 == 0, i0, tl.where(perm1 == 1, i1, tl.where(perm1 == 2, i2, i3)))
    j2 = tl.where(perm2 == 0, i0, tl.where(perm2 == 1, i1, tl.where(perm2 == 2, i2, i3)))
    j3 = tl.where(perm3 == 0, i0, tl.where(perm3 == 1, i1, tl.where(perm3 == 2, i2, i3)))

    x_off = j0 * (d1 * d2 * d3) + j1 * (d2 * d3) + j2 * d3 + j3
    vals = tl.load(X + x_off, mask=valid, other=0.0)
    vals = tl.where(valid, vals, pad_value)

    y_off = i0 * (e1 * e2 * e3) + i1 * (e2 * e3) + i2 * e3 + i3
    tl.store(Y + y_off, vals, mask=offs3 < d3_total)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        pad_left, pad_right = self.pad_size
        pad_value = self.pad_value
        dim1 = self.dim1
        dim2 = self.dim2

        ndim = x.dim()
        shape = list(x.shape)
        if ndim == 1:
            shape = [1, shape[0]]
        elif ndim == 2:
            shape = [shape[0], shape[1]]
        elif ndim == 3:
            shape = [shape[0], shape[1], shape[2], 1]
        elif ndim == 4:
            shape = [shape[0], shape[1], shape[2], shape[3]]
        else:
            last = shape[-1]
            front = 1
            for s in shape[:-1]:
                front = front * s
            shape = [front, last]
            ndim = 2

        d0, d1, d2, d3 = shape[0], shape[1], shape[2], shape[3]

        # perm[k] = Y-dim position that holds X-dim k
        perm = [0, 1, 2, 3]
        perm[dim1], perm[dim2] = perm[dim2], perm[dim1]
        perm0, perm1, perm2, perm3 = perm[0], perm[1], perm[2], perm[3]

        # e[pos] = X-dim that Y-dim pos holds
        e = [0, 0, 0, 0]
        for k in range(4):
            e[perm[k]] = k
        e0, e1, e2, e3 = e[0], e[1], e[2], e[3]

        d3_total = d3 + pad_left + pad_right
        y = torch.empty((e0, e1, e2, e3), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 128
        grid = (e0, e1, e2, triton.cdiv(d3_total, BLOCK_SIZE))
        _transpose_pad_kernel[grid](
            x, y,
            d0, d1, d2, d3,
            e0, e1, e2, e3,
            perm0, perm1, perm2, perm3,
            pad_left, pad_right,
            pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if ndim == 1:
            return y.reshape(e1)
        if ndim == 2:
            return y.reshape(e0, e1)
        if ndim == 3:
            return y.reshape(e0, e1, e2)
        return y


if __name__ == "__main__":
    import torch.nn as nn
    dim1, dim2, pad_size, pad_value = 0, 1, (3, 3), 0
    m = ModelNew(dim1, dim2, pad_size, pad_value)
    refmod = nn.ConstantPad1d(pad_size, pad_value)

    for x in [torch.randn(16, 128), torch.randn(16, 128, 8), torch.randn(2144),
              torch.randn(4, 5, 6, 7)]:
        ref = refmod(torch.transpose(x, dim1, dim2))
        out = m(x)
        print(tuple(x.shape), "match:", torch.allclose(ref, out), tuple(ref.shape), tuple(out.shape))
