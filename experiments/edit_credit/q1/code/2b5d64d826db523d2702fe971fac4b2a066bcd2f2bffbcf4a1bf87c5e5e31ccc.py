import torch
import triton
import triton.language as tl


@triton.jit
def _sin_kernel(x_ptr, out_ptr,
                total,
                BLOCK: tl.constexpr):
    # Elementwise sin over a contiguous (B, S, T, M) tensor.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.sin(x), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        shift_amount = self.shift_amount
        B, S, T, M = x.shape

        # torch.roll (dims (1,2)) implemented by the device backend.
        rolled = torch.roll(x, shifts=shift_amount, dims=(1, 2))

        # sin implemented by a Triton kernel (tl.load / tl.sin / tl.store).
        out = torch.empty_like(rolled)
        total = B * S * T * M
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _sin_kernel[grid](rolled, out, total, BLOCK=BLOCK)
        return out
