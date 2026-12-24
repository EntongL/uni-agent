import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_full_elu_kernel(
    x_ptr,
    out_ptr,
    N,            # last-dim size (runtime scalar, used only for strides)
    n_iters,      # runtime loop bound == K
    BLOCK_N: tl.constexpr,   # power-of-two >= N
    BLOCK_K: tl.constexpr,   # power-of-two >= K
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    bidx = tl.arange(0, BLOCK_N)
    nmask = bidx < N
    vals = tl.load(base + bidx, mask=nmask, other=-1e30)

    alive = (bidx < N).to(tl.int1)
    kidx = tl.arange(0, BLOCK_K)
    res = tl.zeros((BLOCK_K,), dtype=vals.dtype)

    for j in range(n_iters):
        cand = tl.where(alive, vals, -1e30)
        m = tl.max(cand)
        em = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)
        res = tl.where(kidx == j, em, res)
        alive = alive & (vals != m)

    obase = out_ptr + row * BLOCK_K
    tl.store(obase + kidx, res)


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
        BLOCK_N = triton.next_power_of_2(max(N, 2))
        BLOCK_K = triton.next_power_of_2(max(K, 2))
        outp = torch.empty((M, BLOCK_K), dtype=x.dtype, device=dev)
        grid = (M,)
        _topk_full_elu_kernel[grid](x, outp, N, K, BLOCK_N, BLOCK_K)
        if BLOCK_K != K:
            return outp[:, :K].contiguous()
        return outp
