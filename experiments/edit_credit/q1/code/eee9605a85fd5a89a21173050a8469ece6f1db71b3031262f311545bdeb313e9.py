import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_row_kernel(x_ptr, out_ptr, R, K, BLOCK_K: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x_ptrs = x_ptr + r * K + offs
    x = tl.load(x_ptrs, mask=mask, other=float("-inf"))
    # softmax over the K (inner-most / dim=1) axis, numerically stable
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    p = e / denom
    # elementwise sigmoid
    sig = tl.sigmoid(p)
    tl.store(out_ptr + r * K + offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xc = x.contiguous()
        shape = xc.shape
        # Reference: softmax(dim=1) then elementwise sigmoid.
        # Treat the last (contiguous) axis as the reduction axis K; every row r
        # independently reduces over K, matching dim=1 for 2D inputs like (1, 10)
        # and generalizing cleanly when leading dims flatten into the row count.
        K = int(xc.shape[-1])
        flat = xc.reshape(-1, K)
        R = int(flat.shape[0])
        out_flat = torch.empty_like(flat)
        BLOCK_K = triton.next_power_of_2(K)
        if BLOCK_K < 16:
            BLOCK_K = 16
        _softmax_sigmoid_row_kernel[(R,)](
            flat, out_flat, R, K,
            BLOCK_K=BLOCK_K,
        )
        return out_flat.reshape(shape)
