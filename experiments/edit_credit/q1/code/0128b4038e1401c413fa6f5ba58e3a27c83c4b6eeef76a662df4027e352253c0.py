import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_2d_kernel(X, Out,
                    K: tl.constexpr,
                    W: tl.constexpr,
                    KP2: tl.constexpr):
    pid = tl.program_id(0)

    w_offsets = tl.arange(0, W)
    x_ptrs = X + pid * W + w_offsets
    x_row = tl.load(x_ptrs)  # shape (W,)

    # KP2 is next power of 2 >= K
    kp2_offsets = tl.arange(0, KP2)
    k_mask = kp2_offsets < K

    # We'll collect top-K values into a register array of size KP2
    # Use iterative argmax
    x_work = x_row
    # Store results in a (KP2,) vector, initialize to -inf
    topk_vals = tl.full((KP2,), float('-inf'), dtype=x_row.dtype)

    for ki in tl.range(0, K):
        amax_idx = tl.argmax(x_work, axis=0)
        mx = tl.max(x_work)
        # Scatter mx into position ki of topk_vals
        # Use where with a comparison
        topk_vals = tl.where(kp2_offsets == ki, mx, topk_vals)
        # Mask out the selected element
        x_work = tl.where(w_offsets == amax_idx, float('-inf'), x_work)

    # Store only first K elements
    out_ptrs = Out + pid * K + kp2_offsets
    tl.store(out_ptrs, topk_vals, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_squeezed = torch.squeeze(x, dim=self.dim)
        sq_shape = x_squeezed.shape
        ndim = len(sq_shape)

        K = self.k
        W = sq_shape[-1]

        # W must be power of 2 for tl.arange; pad if needed
        # W=16 in this case, which is power of 2
        W_p2 = triton.next_power_of_2(W)

        leading_numel = 1
        for i in range(ndim - 1):
            leading_numel *= sq_shape[i]

        if W_p2 != W:
            # Pad the last dimension
            pad_shape = list(sq_shape[:-1]) + [W_p2]
            x_padded = torch.nn.functional.pad(x_squeezed.reshape(leading_numel, W), (0, W_p2 - W), value=float('-inf'))
        else:
            x_padded = x_squeezed.reshape(leading_numel, W)

        out = torch.empty((leading_numel, K), device=x.device, dtype=x.dtype)
        KP2 = triton.next_power_of_2(K)

        grid = (leading_numel,)
        _topk_2d_kernel[grid](x_padded, out, K=K, W=W_p2, KP2=KP2)

        out_shape = list(sq_shape[:-1]) + [K]
        return out.reshape(out_shape)
