import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rank_kernel(X, N, rank, K: tl.constexpr):
    # rank[p] = number of elements of x strictly greater than x_flat[p] (p-th global linear index)
    row = tl.arange(0, K)[:, None]      # (K,1)
    col = tl.arange(0, 64)[None, :]     # (1,64)
    xk = tl.load(X + row)               # (K,1)  -> x[p]
    cnt = tl.zeros((K, 1), tl.int32)
    for s in tl.range(0, N, 64):
        tile = tl.load(X + s + col)     # (1,64) -> x[s+q]
        cmp = (tile > xk).to(tl.int32)  # (K,64) broadcast
        cnt += tl.sum(cmp, axis=1)      # (K,1)
    tl.store(rank + tl.arange(0, K), tl.sum(cnt, axis=1))


@triton.jit
def _select_kernel(X, rank, topvals, topidx, K: tl.constexpr):
    offs = tl.arange(0, K)
    r = tl.load(rank + offs)
    # iterate k=K-1..0 ; element with rank==k is the (k+1)-th largest
    for k in tl.range(K - 1, -1, -1):
        gsel = tl.sum((r == k).to(tl.int64) * offs.to(tl.int64))
        xg = tl.load(X + gsel)
        elu_v = tl.where(xg > 0, xg, (xg + 1) * tl.exp(xg))
        pos = K - 1 - k
        tl.store(topvals + pos, elu_v)
        tl.store(topidx + pos, gsel)


def _topk_elu(x: torch.Tensor, k: int) -> torch.Tensor:
    dev = x.device
    N = x.numel()
    K = triton.next_power_of_2(k)
    xflat = x.reshape(-1).contiguous()
    rank = torch.empty(K, device=dev, dtype=torch.int32)
    _rank_kernel[(1,)](xflat, N, rank, K=K, num_warps=8)

    topvals = torch.empty(k, device=dev, dtype=x.dtype)
    topidx = torch.empty(k, device=dev, dtype=torch.int64)
    _select_kernel[(1,)](xflat, rank, topvals, topidx, K=K, num_warps=8)
    return topvals


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _topk_elu(x, self.k)


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128]
