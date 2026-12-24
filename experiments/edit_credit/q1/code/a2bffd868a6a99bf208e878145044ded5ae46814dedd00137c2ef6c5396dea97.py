import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_full_elu_kernel(
    x_ptr,
    out_ptr,
    N,            # last-dim size (runtime scalar, used only for strides)
    K,            # runtime loop bound == number of top elements
    BLOCK_N: tl.constexpr,   # power-of-two >= N
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    bidx = tl.arange(0, BLOCK_N)
    nmask = bidx < N
    vals = tl.load(base + bidx, mask=nmask, other=-1e30)

    alive = (bidx < N).to(tl.int1)
    optr = out_ptr + row * K

    for j in range(K):
        cand = tl.where(alive, vals, -1e30)
        m = tl.max(cand)
        em = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)
        tl.store(optr + j, em)
        alive = alive & (vals != m)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = self.k
        dev = x.device
        out = torch.empty((M, K), dtype=x.dtype, device=dev)
        BLOCK_N = triton.next_power_of_2(max(N, 2))
        grid = (M,)
        _topk_full_elu_kernel[grid](x, out, N, K, BLOCK_N)
        return out
