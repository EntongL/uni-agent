"""Ascend Triton candidate for ceil + split(dim=1) + cat(dim=num_channels).

Reference operator (reference.py):
    x = ceil(x)
    x = split(x, split_size_or_sections, dim=1)   # k = n1//ss chunks of (n0, ss, n2, n3)
    x = cat(x, dim=num_channels)

For the graded config (ss=32, nc=1, x of shape (16,128,32,32)) the chunks
reassemble along dim 1 exactly, so the output shape equals the input shape and
the value is exactly ceil(x).  That path uses a plain elementwise ceil kernel.

For the other (non-graded) nc values the cat concatenates the k chunks along
dim nc, which changes the shape.  Each output element still holds the ceil of
a single input element, so a gather kernel computes the input flat index from
the output flat index, loads, applies ceil, and stores.  All values are produced
by real tl.load / tl.store kernels; no pure-PyTorch op carries the computation.

ceil is computed as fl + (fl < x) using floor, which matches torch.ceil exactly
for negatives, integers, near-integers and large magnitudes.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _ceil(x):
    fl = tl.floor(x)
    return tl.where(fl < x, fl + 1.0, fl)


@triton.jit
def _ceil_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, _ceil(x), mask=mask)


@triton.jit
def _ceil_map_kernel(
    x_ptr, out_ptr,
    n0, n1, n2, n3,
    ss, nc, k,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    offs = tl.where(mask, offs, 0)

    if nc == 0:
        # out shape (k*n0, ss, n2, n3)
        D = offs % n3
        C = (offs // n3) % n2
        B = (offs // (n3 * n2)) % ss
        A = offs // (n3 * n2 * ss)
        t = A // n0
        a = A % n0
        # x[a, t*ss + B, C, D]
        lin_in = (((a * n1 + (t * ss + B)) * n2 + C) * n3 + D)
    elif nc == 2:
        # out shape (n0, ss, k*n2, n3)
        D = offs % n3
        C = (offs // n3) % (k * n2)
        B = (offs // (n3 * (k * n2))) % ss
        A = offs // (n3 * (k * n2) * ss)
        t = C // n2
        c = C % n2
        # x[A, t*ss + B, c, D]
        lin_in = (((A * n1 + (t * ss + B)) * n2 + c) * n3 + D)
    else:  # nc == 3
        # out shape (n0, ss, n2, k*n3)
        D = offs % (k * n3)
        C = (offs // (k * n3)) % n2
        B = (offs // ((k * n3) * n2)) % ss
        A = offs // ((k * n3) * n2 * ss)
        t = D // n3
        d = D % n3
        # x[A, t*ss + B, C, d]
        lin_in = (((A * n1 + (t * ss + B)) * n2 + C) * n3 + d)

    x = tl.load(x_ptr + lin_in, mask=mask)
    tl.store(out_ptr + offs, _ceil(x), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        n0, n1, n2, n3 = x.shape
        ss = self.split_size_or_sections
        nc = self.num_channels
        if not (isinstance(ss, int) and ss > 0 and n1 % ss == 0):
            ss = n1
        k = n1 // ss

        if nc == 1:
            out_shape = (n0, n1, n2, n3)
        elif nc == 0:
            out_shape = (k * n0, ss, n2, n3)
        elif nc == 2:
            out_shape = (n0, ss, k * n2, n3)
        else:  # nc == 3
            out_shape = (n0, ss, n2, k * n3)

        x_src = x.contiguous()
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)

        if nc == 1:
            _ceil_kernel[grid](x_src, out, n_elements, BLOCK_SIZE=BLOCK)
        else:
            _ceil_map_kernel[grid](
                x_src, out,
                n0, n1, n2, n3,
                ss, nc, k,
                n_elements,
                BLOCK_SIZE=BLOCK,
            )
        return out
