import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    # Two-level structure to keep the uniform buffer small:
    #   1) compute the full rank vector (BLOCK x BLOCK, tiled CHUNK x CHUNK)
    #   2) gather out[r] = x[j] where rank[j] == r (BLOCK x BLOCK, tiled)
    # rank is a [BLOCK] accumulator used only in a single expression per
    # iteration (no cross-tile mixing), which this Triton build accepts.
    rank = tl.zeros([BLOCK], dtype=tl.float32)
    for jc in tl.range(0, BLOCK, CHUNK):
        jidx = jc + tl.arange(0, CHUNK)
        xj = tl.load(x_ptr + jidx, mask=jidx < N, other=float('inf'))  # [CHUNK]
        for kc in tl.range(0, BLOCK, CHUNK):
            kidx = kc + tl.arange(0, CHUNK)
            xk = tl.load(x_ptr + kidx, mask=kidx < N, other=float('inf'))  # [CHUNK]
            M = (xk[:, None] < xj[None, :]).to(tl.float32)  # [CHUNK, CHUNK]
            rank += tl.sum(M, axis=0)  # [CHUNK]
    for rc in tl.range(0, BLOCK, CHUNK):
        ridx = rc + tl.arange(0, CHUNK)
        for jc in tl.range(0, BLOCK, CHUNK):
            jidx = jc + tl.arange(0, CHUNK)
            xj = tl.load(x_ptr + jidx, mask=jidx < N, other=float('inf'))  # [CHUNK]
            rj = tl.sum(tl.where(jidx[None, :] == ridx[:, None], rank[None, :], 0.0), axis=1)  # [CHUNK]
            contrib = tl.sum(xj[None, :] * (rj[None, :] == ridx[:, None]).to(tl.float32), axis=1)  # [CHUNK]
            result = tl.minimum(tl.maximum(contrib, 0.0), 6.0)
            tl.store(out_ptr + ridx, result, mask=ridx < N)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _sort_relu6_kernel[(1,)](x, out, N, BLOCK=BLOCK, CHUNK=128)
        return out
