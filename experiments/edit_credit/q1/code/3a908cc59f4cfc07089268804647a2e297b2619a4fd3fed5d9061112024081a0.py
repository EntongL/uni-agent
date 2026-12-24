import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_kernel(X, Y,
                  n, m,
                  pad_left, pad_right,
                  pad_value,
                  BLOCK_SIZE: tl.constexpr):
    # X: contiguous (n, m). Y: contiguous (n, m + pad_left + pad_right).
    # Y[r, c] = X[r, c - pad_left] if pad_left <= c < pad_left + m else pad_value
    r = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m_total = m + pad_left + pad_right
    src = offs - pad_left
    valid = (src >= 0) & (src < m) & (offs < m_total)
    vals = tl.load(X + r * m + src, mask=valid, other=0.0)
    vals = tl.where(valid, vals, pad_value)
    tl.store(Y + r * m_total + offs, vals, mask=offs < m_total)


@triton.jit
def _pad1d_1d_kernel(X, Y,
                     m,
                     pad_left, pad_right,
                     pad_value,
                     BLOCK_SIZE: tl.constexpr):
    # X: contiguous (m,). Y: contiguous (m + pad_left + pad_right,).
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m_total = m + pad_left + pad_right
    src = offs - pad_left
    valid = (src >= 0) & (src < m) & (offs < m_total)
    vals = tl.load(X + src, mask=valid, other=0.0)
    vals = tl.where(valid, vals, pad_value)
    tl.store(Y + offs, vals, mask=offs < m_total)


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
        if ndim == 1:
            m = x.shape[0]
            m_total = m + pad_left + pad_right
            y = torch.empty((m_total,), dtype=x.dtype, device=x.device)
            BLOCK_SIZE = 128
            grid = (triton.cdiv(m_total, BLOCK_SIZE),)
            _pad1d_1d_kernel[grid](
                x, y, m, pad_left, pad_right, pad_value,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return y

        # ndim >= 2: fold all dims except the last into a single row axis.
        last = x.shape[-1]
        front = 1
        for s in x.shape[:-1]:
            front = front * s
        x2 = x.reshape(front, last)
        m = last
        m_total = m + pad_left + pad_right
        y2 = torch.empty((front, m_total), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 128
        grid = (front, triton.cdiv(m_total, BLOCK_SIZE))
        _pad1d_kernel[grid](
            x2, y2, front, m, pad_left, pad_right, pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        out = y2.reshape(*x.shape[:-1], m_total)
        return torch.transpose(out, dim1, dim2)


if __name__ == "__main__":
    import torch.nn as nn
    dim1, dim2, pad_size, pad_value = 0, 1, (3, 3), 0
    m = ModelNew(dim1, dim2, pad_size, pad_value)
    refmod = nn.ConstantPad1d(pad_size, pad_value)

    for x in [torch.randn(16, 128), torch.randn(16, 128, 8), torch.randn(2144),
              torch.randn(4, 5, 6, 7)]:
        ref = refmod(torch.transpose(x, dim1, dim2))
        out = m(x)
        print(tuple(x.shape), "match:", torch.allclose(ref, out),
              tuple(ref.shape), tuple(out.shape))
