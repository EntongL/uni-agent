import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                        Cdim, Hdim, Wdim, YW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    w = offs % Wdim
    t1 = offs // Wdim
    h = t1 % Hdim
    bc = t1 // Hdim

    xb_idx = bc * (Hdim * Wdim) + h * Wdim + w
    yb_idx = h * YW + w

    x_val = tl.load(x_ptr + xb_idx, mask=mask)
    y_val = tl.load(y_ptr + yb_idx, mask=mask)

    prod = x_val * y_val
    res = prod * 0.017453292519943295

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)

        Cdim = x.numel() // (x.shape[-2] * x.shape[-1])
        Hdim = x.shape[-2]
        Wdim = x.shape[-1]
        yf = y.reshape(-1, y.shape[-2], y.shape[-1])
        y2d = yf[0].reshape(y.shape[-2], y.shape[-1]).contiguous()
        YW = y2d.shape[-1]

        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _mul_deg2rad_kernel[grid](
            x, y2d, out, n_elements,
            Cdim, Hdim, Wdim, YW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
