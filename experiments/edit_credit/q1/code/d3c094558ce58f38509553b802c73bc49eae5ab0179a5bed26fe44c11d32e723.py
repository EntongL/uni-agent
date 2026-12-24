import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, p_ptr, y_ptr, C, NCHW, BLOCK: tl.constexpr):
    # PReLU activation over the whole flattened (N, C, H, W) tensor.
    #   y[i] = where(x[i] > 0, x[i], p[i % C] * x[i])
    # p is a 1-D tensor of length C (per-channel gain), broadcast over batch.
    # Each program handles one contiguous BLOCK tile of the flat index space.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < NCHW
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    p_idx = offs % C
    p = tl.load(p_ptr + p_idx, mask=m, other=0.0)
    y = tl.where(x > 0.0, x, p * x)
    tl.store(y_ptr + offs, y, mask=m)


@triton.jit
def _row_norm_kernel(y_ptr, out_ptr, R, BLOCK_R: tl.constexpr):
    # Per-row (dim=1) L2 normalize of the contiguous (N, R) rows of y.
    #   out[row] = y[row] / sqrt(sum_j y[row, j]^2)
    # Each program handles one row; the row of length R is contiguous.
    row = tl.program_id(0)
    base = y_ptr + row * R
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for start in range(0, R, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        v = tl.load(base + offs).to(tl.float32)
        acc += v * v
    inv = tl.rsqrt(tl.sum(acc))
    obase = out_ptr + row * R
    for start in range(0, R, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        v = tl.load(base + offs).to(tl.float32)
        tl.store(obase + offs, (v * inv).to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.p = nn.Parameter(torch.full((num_parameters,), float(init), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        R = C * H * W
        dev = x.device
        out = torch.empty_like(x)

        # PReLU into a temporary, in x dtype (keeps y a faithful prelu(x)).
        y = torch.empty_like(x)
        BLOCK = 1024
        NCHW = x.numel()
        nprog = triton.cdiv(NCHW, BLOCK)
        if nprog > 65535:
            nprog = 65535
        _prelu_kernel[(nprog,)](x, self.p, y, C, NCHW, BLOCK=BLOCK)

        # Per-row L2 normalize (dim=1) from y into out.
        BLOCK_R = 1024
        _row_norm_kernel[(N,)](y, out, R, BLOCK_R=BLOCK_R)
        return out
