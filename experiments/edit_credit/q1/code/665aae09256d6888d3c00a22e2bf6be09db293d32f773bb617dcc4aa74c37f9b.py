import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_bucketize_kernel(X_ptr, Y_ptr, BOUNDARIES_ptr, OUT_ptr,
                          M, N, B,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_B: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load x and y tiles
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]

    x_tile = tl.load(x_ptrs, mask=mask_2d, other=0.0)
    y_tile = tl.load(y_ptrs, mask=mask_2d, other=0.0)

    diff = x_tile - y_tile  # (BLOCK_M, BLOCK_N)

    # Load boundaries
    offs_b = tl.arange(0, BLOCK_B)
    mask_b = offs_b < B
    boundaries = tl.load(BOUNDARIES_ptr + offs_b, mask=mask_b, other=float('inf'))

    # For each element in diff, count how many boundaries are <= diff
    # bucketize: index i such that boundaries[i-1] <= val < boundaries[i]
    # result = sum over b of (boundaries[b] <= val)  ... but need to be careful
    # Actually torch.bucketize returns the number of boundaries <= val when right=False (default)
    # Wait: torch.bucketize(input, boundaries) with right=False (default):
    #   returns i such that boundaries[i-1] <= input[i] < boundaries[i]
    #   This is equivalent to: number of boundaries[j] such that boundaries[j] <= input
    #   Actually no. Let me think again.
    #   bucketize with right=False: the returned index i satisfies boundaries[i-1] <= x < boundaries[i]
    #   So it's the count of boundaries that are <= x? No.
    #   If boundaries = [1, 3, 5] and x = 2, then boundaries[0]=1 <= 2 < boundaries[1]=3, so i=1
    #   Count of boundaries <= 2: boundaries[0]=1 <= 2, so count=1. Yes!
    #   If x = 0, then i=0 (before first boundary). Count of boundaries <= 0: 0. Yes!
    #   If x = 5, then boundaries[1]=3 <= 5 < boundaries[2]=5? No, 5 is not < 5.
    #   Actually with right=False: boundaries[i-1] <= x < boundaries[i]
    #   For x=5: boundaries[2]=5, 5 < 5 is false. So we need boundaries[i-1] <= 5 and 5 < boundaries[i]
    #   There's no i where 5 < boundaries[i] since max boundary is 5. So i = len(boundaries) = 3.
    #   Count of boundaries <= 5: all 3. Yes!
    #   So result = sum(boundaries <= x) for right=False.
    #   Wait, let me re-check: for x=2, boundaries=[1,3,5]
    #   boundaries <= 2: [1] -> count 1. And bucketize gives 1. Correct.
    #   For x=3: boundaries <= 3: [1,3] -> count 2. bucketize: boundaries[1]=3 <= 3 < boundaries[2]=5, i=2. Correct.
    #   Hmm wait, but the default for torch.bucketize is right=False.
    #   Actually let me check: torch.bucketize(input, right_boundaries) - the doc says
    #   "Returns the index of the bucket which each value of the input tensor would fall into."
    #   With right=False (default): the bucket i is defined as [boundaries[i-1], boundaries[i])
    #   So the result is the number of boundaries that are <= input value.
    #   Actually no, it's the number of boundaries strictly less than... let me just use:
    #   result = sum over b of (boundaries[b] <= val)  -- this gives count of boundaries <= val
    #   Hmm, but for right=False, x=3 with boundaries=[1,3,5]:
    #   Bucket 2 is [3, 5), so 3 falls in bucket 2. Count of boundaries <= 3 is 2 (1 and 3). Correct.
    #   For right=True, x=3 would fall in bucket 1 ([1,3]). But default is right=False.

    # So: result[m,n] = sum_b (boundaries[b] <= diff[m,n])
    # diff is (BLOCK_M, BLOCK_N), boundaries is (BLOCK_B,)
    # Compare: diff[m,n] >= boundaries[b] for all b
    # Expand: diff[:, :, None] >= boundaries[None, None, :]  -> (BLOCK_M, BLOCK_N, BLOCK_B)
    cmp_result = diff[:, :, None] >= boundaries[None, None, :]  # (BLOCK_M, BLOCK_N, BLOCK_B)
    # Mask out invalid boundaries
    cmp_result = tl.where(mask_b[None, None, :], cmp_result, False)
    bucket_idx = tl.sum(cmp_result.to(tl.int32), axis=2)  # (BLOCK_M, BLOCK_N)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, bucket_idx, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries_shape):
        super().__init__()
        self.boundaries = nn.Parameter(torch.randn(boundaries_shape))

    def forward(self, x, y):
        M, N = x.shape
        B = self.boundaries.shape[0]

        # Ensure boundaries are contiguous and on same device
        boundaries = self.boundaries.contiguous()

        out = torch.empty((M, N), dtype=torch.int64, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_B = max(triton.next_power_of_2(B), 2)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _sub_bucketize_kernel[grid](
            x, y, boundaries, out,
            M, N, B,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_B=BLOCK_B,
        )

        return out
