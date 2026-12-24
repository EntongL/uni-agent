import torch
import triton
import triton.language as tl


@triton.jit
def _fused_any_polar(
    X_ptr,
    OUT_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    """Each program handles one output row.
    X: (M, N) float32 input
    OUT: float32 buffer of size 2*M, laid out as complex64 [re0,im0,re1,im1,...]
    """
    row = tl.program_id(0)
    x_base = X_ptr + row * N

    # Loop over N in tiles to compute logical-any (any nonzero)
    acc = tl.zeros((), dtype=tl.int32)
    for n0 in tl.range(0, N, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        msk = cols < N
        v = tl.load(x_base + cols, mask=msk, other=0.0)
        # nonzero detection
        acc += tl.max((v != 0.0).to(tl.int32), axis=0)

    # any result as float: 0.0 or 1.0
    r = (acc > 0).to(tl.float32)
    # torch.polar(r, r) = r * (cos(r) + i*sin(r))
    cr = r * tl.cos(r)
    ci = r * tl.sin(r)

    # Store interleaved complex64: OUT[2*row]=re, OUT[2*row+1]=im
    tl.store(OUT_ptr + 2 * row, cr)
    tl.store(OUT_ptr + 2 * row + 1, ci)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        M, N = x.shape
        # Allocate raw float32 buffer; we'll reinterpret as complex64
        raw = torch.empty(2 * M, dtype=torch.float32, device=x.device)
        BLOCK_N = min(triton.next_power_of_2(N), 2048)
        _fused_any_polar[(M,)](x, raw, M, N, BLOCK_N=BLOCK_N)
        # Reinterpret as complex64 (no copy, just view)
        return raw.view(torch.complex64)
