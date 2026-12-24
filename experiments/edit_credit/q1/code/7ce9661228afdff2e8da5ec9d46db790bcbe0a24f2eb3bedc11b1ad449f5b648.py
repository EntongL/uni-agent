import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_and_kernel(
    X, E, OUT,
    n_rows,
    NELEM,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_e = tl.arange(0, BLOCK_E)

    mask_m = offs_m < n_rows
    emask = offs_e < NELEM

    ev = tl.load(E + offs_e, mask=emask, other=float("nan"))
    xv = tl.load(X + offs_m, mask=mask_m, other=float("nan"))

    xb = tl.broadcast_to(xv[:, None], (BLOCK_M, BLOCK_E))
    eb = tl.broadcast_to(ev[None, :], (BLOCK_M, BLOCK_E))

    eq = (xb == eb) & emask[None, :]
    cnt = tl.sum(tl.where(eq, 1, 0), axis=1)
    in_set = cnt > 0

    is_one = (xv == 1)
    res = in_set & is_one

    tl.store(OUT + offs_m, res, mask=mask_m)


def _pick_block_e(nelem):
    bp2 = triton.next_power_of_2(nelem)
    if bp2 < 16:
        return 16
    return bp2


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._nelem = int(elements_shape[0])

    def forward(self, x):
        x = x.contiguous()
        orig_shape = x.shape
        flat = x.reshape(-1)
        n_rows = flat.numel()
        out = torch.empty(n_rows, device=x.device, dtype=torch.bool)

        NELEM = self._nelem
        BLOCK_E = _pick_block_e(NELEM)
        BLOCK_M = 128
        grid = (triton.cdiv(n_rows, BLOCK_M),)

        _isin_and_kernel[grid](
            flat, self.elements, out,
            n_rows,
            NELEM,
            BLOCK_M=BLOCK_M,
            BLOCK_E=BLOCK_E,
        )
        return out.reshape(orig_shape)


def get_inputs():
    batch_size = 128
    input_shape = (batch_size, 128)
    return [torch.randint(0, 2, input_shape).float()]


def get_init_inputs():
    batch_size = 128
    input_shape = (batch_size, 128)
    elements_shape = (64,)
    return [input_shape, elements_shape]
