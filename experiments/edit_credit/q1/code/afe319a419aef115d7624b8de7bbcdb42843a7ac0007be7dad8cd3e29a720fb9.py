import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(
    X_ptr,
    Out_ptr,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # X is (M, N), contiguous.
    # relu(x) -> repeat_interleave(2, dim=0) -> output (2*M, N).
    # repeat_interleave repeats each element contiguously:
    #   source row i lands in output rows 2*i and 2*i + 1.
    # Equivalently, output row r reads source row r // 2.
    r = tl.program_id(0)
    src_r = r // 2

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    base = X_ptr + src_r * N + cols
    vals = tl.load(base, mask=mask)
    vals = tl.maximum(vals, 0.0)

    obase = Out_ptr + r * N + cols
    tl.store(obase, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (2 * M,)
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
