import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X, OUT,
    M, N,
    SOFTMAX_DIM: tl.constexpr,
    CNT_DIM: tl.constexpr,
    M_BLK: tl.constexpr,
    N_BLK: tl.constexpr,
):
    """
    Single-pass fused softmax + count_nonzero.

    x shape (M, N). SOFTMAX_DIM and CNT_DIM are in {0, 1} for the 2D case.
    Each program covers one full reduction line (a full column when the
    softmax axis is 0, a full row when the softmax axis is 1), so the softmax
    is computed over the entire axis exactly like F.softmax. The count_nonzero
    axis then spans the whole line, so the sum is taken over that same line and
    written to a single scalar output slot.

    For the reference init (SOFTMAX_DIM=0, CNT_DIM=1):
        softmax over axis 0 (full M), then count_nonzero over axis 1 (full N)
        -> OUT[c] = number of positive entries in column c, shape [M].
    """
    pid = tl.program_id(0)

    if SOFTMAX_DIM == 0:
        # Softmax along axis 0: one program per column. OUT has M slots.
        col = pid % M
        offs_n = tl.arange(0, N_BLK)
        x = tl.load(X + offs_n * N + col)            # [N_BLK]
        m = tl.max(x)
        e = tl.exp(x - m)
        denom = tl.sum(e)
        sm = e / denom                               # [N_BLK]
        nz = (sm > 0).to(tl.int64)
        cnt = tl.sum(nz)
        if CNT_DIM == 0:
            tl.store(OUT + col, cnt)
        else:
            tl.store(OUT + pid, cnt)
    else:
        # Softmax along axis 1: one program per row. OUT has N slots.
        row = pid
        offs_m = tl.arange(0, M_BLK)
        x = tl.load(X + row * N + offs_m)            # [M_BLK]
        m = tl.max(x)
        e = tl.exp(x - m)
        denom = tl.sum(e)
        sm = e / denom                               # [M_BLK]
        nz = (sm > 0).to(tl.int64)
        cnt = tl.sum(nz)
        if CNT_DIM == 0:
            tl.store(OUT + row, cnt)
        else:
            tl.store(OUT + pid, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        SD = self.input_size
        CD = self.output_size

        if SD == 0:
            OUT = torch.empty((M,), device=x.device, dtype=torch.int64)
            _softmax_count_nonzero_kernel[(M,)](
                x, OUT, M, N,
                SOFTMAX_DIM=0, CNT_DIM=CD,
                M_BLK=triton.next_power_of_2(N), N_BLK=triton.next_power_of_2(N),
            )
        else:
            OUT = torch.empty((N,), device=x.device, dtype=torch.int64)
            _softmax_count_nonzero_kernel[(N,)](
                x, OUT, M, N,
                SOFTMAX_DIM=1, CNT_DIM=CD,
                M_BLK=triton.next_power_of_2(M), N_BLK=triton.next_power_of_2(M),
            )
        return OUT


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
