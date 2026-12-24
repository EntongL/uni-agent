import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, elem_ptr, out_ptr, total_x, actual_elem_n, ELEM_N: tl.constexpr, BLOCK_X: tl.constexpr, BLOCK_E: tl.constexpr):
    found = tl.zeros((), dtype=tl.int1)
    eidx = tl.arange(0, BLOCK_E)
    xidx = tl.arange(0, BLOCK_X)

    for xs in range(0, total_x, BLOCK_X):
        xoffs = xs + xidx
        xmask = xoffs < total_x
        xv = tl.load(x_ptr + xoffs, mask=xmask, other=0.0)

        for es in range(0, ELEM_N, BLOCK_E):
            eoffs = es + eidx
            emask = eoffs < actual_elem_n
            ev = tl.load(elem_ptr + eoffs, mask=emask, other=0.0)

            cmp = (xv[:, None] == ev[None, :])
            valid = (xmask[:, None] & emask[None, :])
            cmp = cmp & valid
            hit = tl.max(cmp.to(tl.int1))
            found = found | hit

    tl.store(out_ptr, found)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x_1d = x.reshape(-1)
        total_x = x_1d.numel()
        elem_n = elements.numel()

        epow2 = 1
        while epow2 < elem_n:
            epow2 *= 2

        if epow2 != elem_n:
            padded = torch.zeros(epow2, device=elements.device, dtype=elements.dtype)
            padded[:elem_n] = elements
            elems_arg = padded
        else:
            elems_arg = elements

        out = torch.empty((), dtype=torch.bool, device=x.device)

        BLOCK_X = 16
        BLOCK_E = 16
        _isin_any_kernel[(1,)](
            x_1d, elems_arg, out,
            total_x, elem_n,
            ELEM_N=epow2,
            BLOCK_X=BLOCK_X,
            BLOCK_E=BLOCK_E,
        )
        return out
