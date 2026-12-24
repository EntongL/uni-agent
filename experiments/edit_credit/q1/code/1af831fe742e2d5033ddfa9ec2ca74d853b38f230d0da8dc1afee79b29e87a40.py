import torch
import triton
import triton.language as tl


# Output buffer is a contiguous float32 tensor of shape [N, 2]; element i of the
# final complex64 result is re=buf[i,0], im=buf[i,1]. We write both halves here so
# the host only needs a zero-copy .view(torch.complex64).
@triton.jit
def _row_any_polar_kernel(
    x_ptr,          # *fp32  [M, C] contiguous, reducing dim=1
    out_ptr,        # *fp32  [M, 2] contiguous  (col0=re, col1=im)
    C,              # cols
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * C

    anynz = tl.zeros((), dtype=tl.int32)
    for start in tl.range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        vals = tl.load(base + offs, mask=mask, other=0.0)
        nz = tl.where((vals != 0.0) & mask, 1, 0)
        anynz = anynz + tl.max(nz, 0)

    r = tl.where(anynz > 0, 1.0, 0.0).to(tl.float32)
    # polar(r, r): r==0 -> 0+0i ; r==1 -> cos(1)+i*sin(1)
    re = r * tl.cos(r)
    im = r * tl.sin(r)

    ob = out_ptr + row * 2
    tl.store(ob + 0, re)
    tl.store(ob + 1, im)


@triton.jit
def _col_any_polar_kernel(
    x_ptr,          # *fp32  [M, C] contiguous, reducing dim=0
    out_ptr,        # *fp32  [C, 2] contiguous
    M, C,           # M rows, C cols
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    anynz = tl.zeros((), dtype=tl.int32)
    for start in tl.range(0, M, BLOCK_R):
        ridx = start + tl.arange(0, BLOCK_R)
        mask = ridx < M
        ptrs = x_ptr + ridx * C + col
        vals = tl.load(ptrs, mask=mask, other=0.0)
        nz = tl.where((vals != 0.0) & mask, 1, 0)
        anynz = anynz + tl.max(nz, 0)

    r = tl.where(anynz > 0, 1.0, 0.0).to(tl.float32)
    re = r * tl.cos(r)
    im = r * tl.sin(r)

    ob = out_ptr + col * 2
    tl.store(ob + 0, re)
    tl.store(ob + 1, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        d = self.input_size
        dev = x.device
        x32 = x if x.dtype == torch.float32 else x.to(torch.float32)

        if x32.dim() == 2:
            M, C = x32.shape
            if d == 1:
                N = M
                buf = torch.empty((N, 2), dtype=torch.float32, device=dev)
                _row_any_polar_kernel[(N,)](x32, buf, C, BLOCK_C=1024)
            else:  # d == 0
                N = C
                buf = torch.empty((N, 2), dtype=torch.float32, device=dev)
                _col_any_polar_kernel[(N,)](x32, buf, M, C, BLOCK_R=1024)
            return buf.view(torch.complex64).reshape(N)
        else:
            xs = x32.movedim(d, -1).reshape(-1, x32.shape[d])
            reduced_len = x32.shape[d]
            N = xs.shape[0]
            buf = torch.empty((N, 2), dtype=torch.float32, device=dev)
            _row_any_polar_kernel[(N,)](xs, buf, reduced_len, BLOCK_C=1024)
            out_shape = list(x32.shape[:d]) + list(x32.shape[d + 1:])
            return buf.view(torch.complex64).reshape(N).reshape(out_shape)
