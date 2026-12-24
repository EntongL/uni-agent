import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(X_ptr, OUT_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """
    X: (M, N) float32
    OUT: (M,) complex64
    For each row m: val = 1.0 if any(x[m,n] != 0 for n) else 0.0
    OUT[m] = val * exp(i * val) = val*cos(val) + i*val*sin(val)
    """
    row = tl.program_id(0)
    x_base = X_ptr + row * N

    # Loop over the row in tiles to compute any
    any_nonzero = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_base + cols, mask=mask, other=0.0)
        # nonzero check
        nz = (vals != 0.0).to(tl.int32)
        any_nonzero = any_nonzero | tl.max(nz, axis=0)

    # Convert to float
    val = any_nonzero.to(tl.float32)

    # polar(val, val) = val * cos(val) + i * val * sin(val)
    c = tl.cos(val)
    s = tl.sin(val)
    real = val * c
    imag = val * s

    # Store complex64: real and imag interleaved as float32 pairs
    # complex64 in memory is (real, imag) as two consecutive float32
    out_base = OUT_ptr + row * 2
    tl.store(out_base, real)
    tl.store(out_base + 1, imag)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty(M, dtype=torch.complex64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _any_polar_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
