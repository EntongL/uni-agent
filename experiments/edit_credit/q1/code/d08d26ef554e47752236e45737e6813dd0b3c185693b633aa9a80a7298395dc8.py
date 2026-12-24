import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_sort_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # One program handles one input row.  Computes the linear projection for the
    # row, applies tanh, then sorts the N output values in ascending order in
    # registers.  Avoids tl.dot (unreliable on this NPU) by reducing over K.
    # BLOCK_N is the next power of two >= N; padding lanes hold +inf so they sort
    # to the end and are masked out on store.
    row = tl.program_id(0)
    rn = tl.arange(0, BLOCK_N)
    nmask = rn < N
    x_row = tl.load(x_ptr + row * K + tl.arange(0, BLOCK_K))
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w_blk = tl.load(w_ptr + rn[:, None] * K + (k0 + tl.arange(0, BLOCK_K))[None, :],
                        mask=nmask[:, None], other=0.0)
        acc += tl.sum(w_blk * x_row[None, :], axis=1)
    bias = tl.load(b_ptr + rn, mask=nmask, other=0.0)
    acc = tl.where(nmask, acc + bias, 0.0)
    y = tl.math.tanh(acc)
    y = tl.where(nmask, y, float('inf'))
    y = tl.sort(y, 0)
    tl.store(out_ptr + row * N + rn, y, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        B = x.shape[0]
        N = self.linear.weight.shape[0]
        K = self.linear.weight.shape[1]
        out = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _fused_linear_tanh_sort_kernel[(B,)](
            x, self.linear.weight, self.linear.bias, out,
            N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
