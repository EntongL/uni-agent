import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(X_ptr, ISIN_ptr, OUT_ptr,
                     M, N, K,
                     BLOCK_SIZE: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_m = offs_m < M

    # X is (M, N), flattened index = row * N + col
    # Each program handles BLOCK_SIZE elements of the flattened M*N tensor
    total = M * N
    # Use 1D indexing over the flattened tensor
    # pid covers BLOCK_SIZE contiguous elements
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < total

    x_val = tl.load(X_ptr + idx, mask=mask, other=0.0)
    x_abs = tl.abs(x_val)

    # Now check if x_abs is in the set of K values from ISIN_ptr
    # Loop over K values in chunks
    found = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for k_start in range(0, K, BLOCK_K):
        k_idx = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_idx < K
        k_val = tl.load(ISIN_ptr + k_idx, mask=k_mask, other=float('inf'))
        # Compare: x_abs (BLOCK_SIZE) vs k_val (BLOCK_K)
        # Shape: (BLOCK_SIZE, 1) vs (1, BLOCK_K) -> (BLOCK_SIZE, BLOCK_K)
        match = (x_abs[:, None] == k_val[None, :]) & k_mask[None, :]
        found = found | tl.max(match.to(tl.int1), axis=1)

    tl.store(OUT_ptr + idx, found, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.isin_input.shape[0]
        total = M * N
        out = torch.empty(total, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 256
        BLOCK_K = 64
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _abs_isin_kernel[grid](
            x, self.isin_input, out,
            M, N, K,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_K=BLOCK_K,
        )

        return out.view(M, N)
