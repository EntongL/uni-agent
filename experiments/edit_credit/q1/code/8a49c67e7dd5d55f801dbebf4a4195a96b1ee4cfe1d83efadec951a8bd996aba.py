import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(
    x_ptr, out_f32_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For each row i in [0, M):
      - Check if any element in row i is non-zero (torch.any along dim=1)
      - If any non-zero: r=1.0, theta=1.0 -> polar(r,theta) = cos(1)+i*sin(1)
      - If all zero: r=0.0, theta=0.0 -> polar = 0
    out_f32_ptr points to a float32 tensor of shape (2*M,) that is the
    underlying storage of a complex64 tensor of shape (M,).
    Layout: [re0, im0, re1, im1, ...]
    So element i: real at index 2*i, imag at index 2*i+1.
    """
    row = tl.program_id(0)
    base = x_ptr + row * N

    # Load and reduce: check if any element is non-zero
    any_nonzero = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.int32)
        any_nonzero = tl.maximum(any_nonzero, tl.max(nz, axis=0))

    # cos(1.0) and sin(1.0)
    COS1 = 0.5403023058681398
    SIN1 = 0.8414709848078965

    real_val = tl.where(any_nonzero == 1, COS1, 0.0)
    imag_val = tl.where(any_nonzero == 1, SIN1, 0.0)

    # Store into float32 view of complex64 storage
    tl.store(out_f32_ptr + 2 * row, real_val)
    tl.store(out_f32_ptr + 2 * row + 1, imag_val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        M, N = x.shape
        # Allocate complex64 output
        out = torch.empty((M,), dtype=torch.complex64, device=x.device)
        # View underlying storage as float32 (2*M elements)
        out_f32 = out.view(torch.float32)  # shape (2*M,)
        BLOCK_SIZE = min(triton.next_power_of_2(N), 1024)
        _any_polar_kernel[(M,)](x, out_f32, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
