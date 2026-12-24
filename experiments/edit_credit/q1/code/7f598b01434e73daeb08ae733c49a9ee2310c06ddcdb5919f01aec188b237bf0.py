import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr, w_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes one diagonal output element out[m] =
    #   hardshrink( sum_k x[m, k] * W[m, k] )
    # where W is the nn.Linear weight of shape (N, K) and out[m] uses the
    # m-th row of the linear output (diag of the M x N result).
    m = tl.program_id(0)
    if m >= M:
        return

    acc = tl.zeros((1,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < K
        x_val = tl.load(x_ptr + m * K + k, mask=k_mask, other=0.0)
        w_val = tl.load(w_ptr + m * K + k, mask=k_mask, other=0.0)
        acc += tl.sum(x_val * w_val)

    result = tl.where(tl.abs(acc) < 0.5, 0.0, acc)
    tl.store(out_ptr + m, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        weight = self.linear.weight  # shape (out_features, in_features)
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_K = 64
        grid = (M,)
        _linear_diag_hardshrink_kernel[grid](
            x, weight, out,
            M, self.out_features, K,
            BLOCK_M=1,
            BLOCK_K=BLOCK_K,
            num_warps=1,
        )
        return out
