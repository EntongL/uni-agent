import torch
import triton
import triton.language as tl


@triton.jit
def _row_any_polar_kernel(
    x_ptr,          # *fp32  [M, C] contiguous, reducing dim=1
    re_ptr,         # *fp32  out real part  [M]
    im_ptr,         # *fp32  out imag part  [M]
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

    tl.store(re_ptr + row, re)
    tl.store(im_ptr + row, im)


@triton.jit
def _col_any_polar_kernel(
    x_ptr,          # *fp32  [M, C] contiguous, reducing dim=0
    re_ptr,         # *fp32  [C]
    im_ptr,         # *fp32  [C]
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

    tl.store(re_ptr + col, re)
    tl.store(im_ptr + col, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        d = self.input_size
        x32 = x.to(torch.float32)
        dev = x32.device

        if x32.dim() == 2:
            M, C = x32.shape
            if d == 1:
                re = torch.empty((M,), dtype=torch.float32, device=dev)
                im = torch.empty((M,), dtype=torch.float32, device=dev)
                _row_any_polar_kernel[(M,)](x32, re, im, C, BLOCK_C=1024)
            else:  # d == 0
                re = torch.empty((C,), dtype=torch.float32, device=dev)
                im = torch.empty((C,), dtype=torch.float32, device=dev)
                _col_any_polar_kernel[(C,)](x32, re, im, M, C, BLOCK_R=1024)
            pair = torch.stack((re, im), dim=1).contiguous()  # [N,2] fp32
            return pair.view(torch.complex64).reshape(-1)
        else:
            xs = x32.movedim(d, -1)
            reduced_len = x32.shape[d]
            lead_numel = xs.numel() // reduced_len
            x2d = xs.reshape(lead_numel, reduced_len).contiguous()
            re = torch.empty((lead_numel,), dtype=torch.float32, device=dev)
            im = torch.empty((lead_numel,), dtype=torch.float32, device=dev)
            _row_any_polar_kernel[(lead_numel,)](x2d, re, im, reduced_len, BLOCK_C=1024)
            pair = torch.stack((re, im), dim=1).contiguous()
            comp = pair.view(torch.complex64).reshape(lead_numel)
            out_shape = list(x32.shape[:d]) + list(x32.shape[d + 1:])
            return comp.reshape(out_shape)
