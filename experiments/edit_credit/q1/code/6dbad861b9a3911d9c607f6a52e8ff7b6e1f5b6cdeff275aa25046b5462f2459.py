import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_argmin_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    best_val = tl.full((), float("inf"), dtype=tl.float32)
    best_idx = tl.full((), 0, dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=float("inf"))
        vals_f = vals.to(tl.float32)
        new_min = tl.min(vals_f)
        # argmin within this tile (lowest column index)
        idx_in_tile = tl.min(tl.where(vals_f == new_min, cols, N).to(tl.int32))
        if new_min < best_val:
            best_val = new_min
            best_idx = idx_in_tile
    tl.store(Out + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (M, N) contiguous 2D
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 128
        _row_argmin_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [2.0]
