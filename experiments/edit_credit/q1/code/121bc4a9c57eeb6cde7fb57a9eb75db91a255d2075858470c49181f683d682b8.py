import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_full_elu_kernel(
    x_ptr,
    out_ptr,
    N,            # runtime last-dim size (stride)
    K: tl.constexpr,        # top-k count (== loop bound, power-of-two here)
    BN: tl.constexpr,       # power-of-two >= N
):
    row = tl.program_id(0)
    b = tl.arange(0, BN)
    v = tl.load(x_ptr + row * N + b, mask=b < N, other=-1e30)
    w = v  # working copy, nullified max each step

    for j in tl.static_range(K):
        m = tl.max(w)
        em = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)
        tl.store(out_ptr + row * K + j, em)
        w = tl.where(w == m, -1e30, w)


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
        BN = triton.next_power_of_2(max(N, 2))
        KC = triton.next_power_of_2(max(K, 2))
        grid = (M,)
        _topk_full_elu_kernel[grid](x, out, N, KC, BN)
        return out
