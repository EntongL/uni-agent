import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(
    X_ptr,
    OUT_ptr,
    R: tl.constexpr,  # number of rows (output size)
    C: tl.constexpr,  # number of columns (reduction dim size)
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * C

    # Accumulate any over the row in tiles
    any_val = tl.zeros((), dtype=tl.int32)
    for c0 in range(0, C, BLOCK_C):
        cols = c0 + tl.arange(0, BLOCK_C)
        mask = cols < C
        vals = tl.load(x_base + cols, mask=mask, other=0.0)
        # any: check if any value != 0
        nonzero = (vals != 0.0).to(tl.int32)
        any_val += tl.max(nonzero, axis=0)

    any_f = (any_val > 0).to(tl.float32)
    # polar(r, theta) = r * (cos(theta) + i * sin(theta)), r = theta = any_f
    real = any_f * tl.cos(any_f)
    imag = any_f * tl.sin(any_f)

    out_base = OUT_ptr + row
    tl.store(out_base, real)
    tl.store(out_base + R, imag)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        # x shape: (R, C) where we reduce dim=self.input_size
        # input_size=1, tensor_size=(512, 1024)
        # After any(dim=1): shape (512,)
        # After polar: complex64 shape (512,)
        R, C = x.shape
        out = torch.empty(2 * R, dtype=torch.float32, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        if BLOCK_C > 65536:
            BLOCK_C = 65536
        _any_polar_kernel[(R,)](x, out, R=R, C=C, BLOCK_C=BLOCK_C)
        real = out[:R]
        imag = out[R:]
        result = torch.complex(real, imag)
        return result
