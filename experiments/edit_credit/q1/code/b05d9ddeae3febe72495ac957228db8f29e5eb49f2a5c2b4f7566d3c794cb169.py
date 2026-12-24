import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_last_dim_kernel(X, Out,
                          K: tl.constexpr,
                          W: tl.constexpr,
                          W_P2: tl.constexpr,
                          KP2: tl.constexpr):
    pid = tl.program_id(0)
    w_p2_offsets = tl.arange(0, W_P2)
    w_mask = w_p2_offsets < W

    x_ptrs = X + pid * W + w_p2_offsets
    x_row = tl.load(x_ptrs, mask=w_mask, other=float('-inf'))

    kp2_offsets = tl.arange(0, KP2)
    k_mask = kp2_offsets < K
    x_work = x_row
    topk_vals = tl.full((KP2,), float('-inf'), dtype=x_row.dtype)

    for ki in tl.range(0, K):
        amax_idx = tl.argmax(x_work, axis=0)
        mx = tl.max(x_work)
        topk_vals = tl.where(kp2_offsets == ki, mx, topk_vals)
        x_work = tl.where(w_p2_offsets == amax_idx, float('-inf'), x_work)

    out_ptrs = Out + pid * K + kp2_offsets
    tl.store(out_ptrs, topk_vals, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.k
        x_shape = list(x.shape)
        ndim = len(x_shape)

        if ndim > 1 and x_shape[self.dim] == 1:
            sq_shape = x_shape[:self.dim] + x_shape[self.dim+1:]
        else:
            sq_shape = x_shape

        W = sq_shape[-1]
        M = 1
        for s in sq_shape[:-1]:
            M *= s

        x_2d = x.contiguous().view(M, W)
        out_2d = torch.empty((M, K), device=x.device, dtype=x.dtype)

        W_P2 = triton.next_power_of_2(W)
        KP2 = triton.next_power_of_2(K)

        _topk_last_dim_kernel[(M,)](x_2d, out_2d, K=K, W=W, W_P2=W_P2, KP2=KP2)

        out_shape = list(sq_shape[:-1]) + [K]
        return out_2d.view(out_shape)
