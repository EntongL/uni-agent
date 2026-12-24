import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_topk_kernel(X_ptr, OUT_ptr,
                         S1, S2, S3,
                         K: tl.constexpr,
                         SQUEEZE_APPLIED: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)

    # Input is always 4D: (S0, S1, S2, S3)
    # row_idx maps to flattened leading dims of the *squeezed* tensor
    # If not squeezed: leading dims are (S0, S1, S2), row_idx -> (b, ch, h)
    # If squeezed (S1==1): leading dims are (S0, S2), row_idx -> (b, h), ch=0

    h = row_idx % S2
    if SQUEEZE_APPLIED:
        ch = 0
        b = row_idx // S2
    else:
        ch = (row_idx // S2) % S1
        b = row_idx // (S2 * S1)

    # Input pointer: X[b, ch, h, :]
    input_base = X_ptr + (b * S1 * S2 + ch * S2 + h) * S3

    # Load the full row of S3 elements
    cols = tl.arange(0, BLOCK_N)
    mask_n = cols < S3
    x_vals = tl.load(input_base + cols, mask=mask_n, other=float('-inf'))

    # Output base pointer
    if SQUEEZE_APPLIED:
        out_base = OUT_ptr + (b * S2 + h) * K
    else:
        out_base = OUT_ptr + (b * S1 * S2 + ch * S2 + h) * K

    # Iteratively find top-K by repeated argmax
    for k_iter in tl.range(0, K):
        val = tl.max(x_vals, axis=0)
        tl.store(out_base + k_iter, val)
        # Mask out all occurrences of this max value
        x_vals = tl.where(x_vals == val, float('-inf'), x_vals)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        squeeze_applied = (x.shape[self.dim] == 1)

        x_squeezed = torch.squeeze(x, dim=self.dim)
        out_shape = x_squeezed.shape
        N = out_shape[-1]
        K = self.k

        M = 1
        for s in out_shape[:-1]:
            M *= s

        out = torch.empty(out_shape[:-1] + (K,), dtype=x.dtype, device=x.device)

        BLOCK_N = triton.next_power_of_2(N)

        # Original 4D shape components
        S1 = orig_shape[1]
        S2 = orig_shape[2]
        S3 = orig_shape[3]

        grid = (M,)
        _squeeze_topk_kernel[grid](
            x, out,
            S1, S2, S3,
            K=K,
            SQUEEZE_APPLIED=squeeze_applied,
            BLOCK_N=BLOCK_N,
        )

        return out
