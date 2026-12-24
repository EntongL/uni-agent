import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, IDX, RES, N, BLOCK_SIZE: tl.constexpr):
    # One program per row.  Reference computes:
    #   idx = torch.argmax(x, dim=1, keepdim=True)  -> (M,1) int64, index of the
    #           first (leftmost) maximum in each row of x (M, N)
    #   out = torch.rsqrt(idx + 1e-10)              -> (M,1) float32
    # IDX is an (M,) int64 buffer holding the per-row first-max index.
    # RES is an (M,) float32 buffer holding rsqrt(index + 1e-10).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))

    idx = tl.argmax(x, axis=0)  # int32 index of the first maximum
    tl.store(IDX + row, idx.to(tl.int64))

    r = tl.rsqrt(idx.to(tl.float32) + 1e-10)
    tl.store(RES + row, r)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        dev = x.device
        idx = torch.empty(M, dtype=torch.int64, device=dev)
        res = torch.empty(M, dtype=torch.float32, device=dev)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, idx, res, N, BLOCK_SIZE=BLOCK_SIZE)
        return res.view(M, 1)
