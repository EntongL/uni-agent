import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # One program per row.  Reference computes:
    #   idx = torch.argmax(x, dim=1, keepdim=True)  -> (M,1) int64, index of the
    #           first (leftmost) maximum in each row of x (M, N)
    #   out = torch.rsqrt(idx + 1e-10)              -> (M,1) float32
    # OUT is a flat int64 buffer of length 2*M: OUT[0:M]   holds the per-row
    # argmax index, OUT[M:2M] holds the per-row rsqrt(index + 1e-10) result
    # (stored as its bit pattern).  ModelNew views the two halves and converts.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))

    idx = tl.argmax(x, axis=0)  # int32 index of the first maximum
    idx64 = idx.to(tl.int64)

    tl.store(OUT + row, idx64)

    r = tl.rsqrt(idx.to(tl.float32) + 1e-10)
    tl.store(OUT + M + row, r.to(tl.int64, bitcast=True))


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        dev = x.device
        out = torch.empty(2 * M, dtype=torch.int64, device=dev)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        res = out[M:2 * M].view(torch.float32).view(M, 1)
        return res
