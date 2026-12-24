import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(
    X_ptr,
    OUT_ptr,
    R,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * C

    # Accumulate any over the row in tiles
    any_val = tl.zeros((), dtype=tl.int32)
    for c0 in tl.range(0, C, BLOCK_C):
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

    # complex64 memory layout: interleaved [re0, im0, re1, im1, ...]
    # OUT_ptr points to a float32 view of the complex64 buffer
    out_idx = row * 2
    tl.store(OUT_ptr + out_idx, real)
    tl.store(OUT_ptr + out_idx + 1, imag)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        R, C = x.shape
        # Allocate complex64 output, view as float32 for Triton store
        out_c64 = torch.empty(R, dtype=torch.complex64, device=x.device)
        out_f32 = out_c64.view(torch.float32)  # shape (2*R,) interleaved
        BLOCK_C = min(triton.next_power_of_2(C), 1024)
        _any_polar_kernel[(R,)](x, out_f32, R, C, BLOCK_C=BLOCK_C)
        return out_c64
