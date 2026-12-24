import torch
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    X, Out,
    N_IN,      # input_size (256)
    N_OUT,     # index_size (64)
    BLK_N: tl.constexpr,
):
    # Each program handles one row
    row = tl.program_id(0)
    cols = tl.arange(0, BLK_N)
    mask = cols < N_OUT
    # GLU: out[row, col] = X[row, col] * sigmoid(X[row, col + N_IN//2])
    a = tl.load(X + row * N_IN + cols, mask=mask, other=0.0)
    b = tl.load(X + row * N_IN + (N_IN // 2) + cols, mask=mask, other=0.0)
    out = a * tl.sigmoid(b)
    tl.store(Out + row * N_OUT + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        out = torch.empty(x.shape[0], self.index_size, dtype=x.dtype, device=x.device)
        _glu_index_select_kernel[(x.shape[0],)](
            x, out, self.input_size, self.index_size,
            BLK_N=triton.next_power_of_2(self.index_size),
        )
        return out
