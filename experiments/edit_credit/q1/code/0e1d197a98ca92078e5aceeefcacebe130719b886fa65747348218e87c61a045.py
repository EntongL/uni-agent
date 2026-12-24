import torch
import triton
import triton.language as tl


@triton.jit
def _affine_1d_kernel(X, A, B, Y, BLOCK_SIZE: tl.constexpr):
    # elementwise: y[i] = (x[i] - a) * b
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(A)
    b = tl.load(B)
    x = tl.load(X + offs)
    y = (x - a) * b
    tl.store(Y + offs, y)


@triton.jit
def _affine_2d_kernel(X, A, B, Y, R0, C0, stride_xr, stride_xc, stride_yr, stride_yc, BLOCK_SIZE: tl.constexpr):
    # elementwise over a 2D tensor: y[r, c] = (x[r, c] - a) * b
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = offs // C0
    c = offs % C0
    mask = (r < R0) & (c < C0)
    a = tl.load(A)
    b = tl.load(B)
    xp = X + r * stride_xr + c * stride_xc
    x = tl.load(xp, mask=mask)
    y = (x - a) * b
    yp = Y + r * stride_yr + c * stride_yc
    tl.store(yp, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = torch.as_tensor(x)
        a = torch.as_tensor(self.a)
        b = torch.as_tensor(self.b)

        # Contiguous 1D view (covers 0-dim scalar and 1D tensors).
        xc = x.contiguous()
        if xc.ndim <= 1:
            flat = xc.reshape(-1)
            total = flat.numel()
            BLOCK = 128
            grid = (triton.cdiv(max(total, 1), BLOCK),)
            y = torch.empty_like(flat)
            _affine_1d_kernel[grid](flat, a, b, y, BLOCK_SIZE=BLOCK)
            return y.reshape(xc.shape)

        # General n-D path: reshape to a 2D (rows, cols) view with known strides.
        orig_shape = x.shape
        nd = x.ndim
        rows = int(x.shape[0])
        cols = int(torch.numel(x)) // rows if rows != 0 else 0
        flat = xc.reshape(rows, cols)
        r0 = flat.shape[0]
        c0 = flat.shape[1]
        sxr = int(flat.stride(0))
        sxc = int(flat.stride(1))
        yflat = torch.empty_like(flat)
        syr = int(yflat.stride(0))
        syc = int(yflat.stride(1))
        total = r0 * c0
        BLOCK = 128
        grid = (triton.cdiv(max(total, 1), BLOCK),)
        _affine_2d_kernel[grid](flat, a, b, yflat, r0, c0, sxr, sxc, syr, syc, BLOCK_SIZE=BLOCK)
        return yflat.reshape(orig_shape)
