import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a, b, scale):
        M, K = a.shape
        K2, N = b.shape
        assert K == K2

        out = torch.empty((M, N), dtype=torch.float16, device=a.device)

        # Launch Triton kernel
        _matmul_row_scale_kernel[(M, N)](
            a, b, scale, out,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            scale.stride(0),
            out.stride(0), out.stride(1),
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=32,
            GROUP_M=8,
            num_warps=4,
            num_stages=3,
        )

        return out


@triton.jit
def _matmul_row_scale_kernel(
    A_ptr, B_ptr, Scale_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_sm,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Program ID
    pid = tl.program_id(0)

    # Grid is (M, N) but we use a 2D grid mapping
    # Actually, let's use a 1D grid with M*N blocks and map to 2D
    # But the launch uses (M, N) as grid, so pid is 1D index over M*N
    # Let's restructure: use a 2D grid

    # Actually, the launch is _matmul_row_scale_kernel[(M, N)] which means
    # grid is 2D: (M, N). So we need to use program_id(0) and program_id(1)
    # But wait, Triton's grid specification: if you pass (M, N), it's a 2D grid
    # where program_id(0) ranges over M and program_id(1) ranges over N.

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Compute the starting indices for this block
    # Use grouped ordering for better L2 cache utilization
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid_m // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)

    pid_m = first_pid_m + ((pid_m % num_pid_in_group) % group_size_m)
    pid_n = (pid_m % num_pid_in_group) // group_size_m

    # Wait, I mixed up. Let me redo the grouped mapping properly.
    # The standard grouped mapping from Triton tutorial:
    # pid is 1D, but here we have 2D grid. Let me just use simple mapping.

    # Simple mapping: pid_m and pid_n directly
    # offset_am = pid_m * BLOCK_M
    # offset_bn = pid_n * BLOCK_N

    # Let's use the simple approach first
    offset_am = pid_m * BLOCK_M
    offset_bn = pid_n * BLOCK_N

    # Compute pointers
    # A: (M, K), B: (K, N)
    # We want C[m, n] = sum_k A[m, k] * B[k, n] * scale[m]

    # Load scale for this row block
    # scale is (M,), we need scale[m] for m in [offset_am, offset_am + BLOCK_M)
    scale_offsets = offset_am + tl.arange(0, BLOCK_M)
    scale_mask = scale_offsets < M
    scale_vals = tl.load(Scale_ptr + scale_offsets * stride_sm, mask=scale_mask, other=0.0)
    # scale_vals is (BLOCK_M,) in fp16, convert to fp32
    scale_vals = scale_vals.to(tl.float32)

    # Initialize accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Loop over K in blocks
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offsets = k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K

        # Load A block: (BLOCK_M, BLOCK_K)
        a_ptrs = A_ptr + (offset_am + tl.arange(0, BLOCK_M))[:, None] * stride_am + k_offsets[None, :] * stride_ak
        a_mask = (offset_am + tl.arange(0, BLOCK_M)[:, None] < M) & (k_offsets[None, :] < K)
        a_block = tl.load(a_ptrs, mask=a_mask, other=0.0)
        a_block = a_block.to(tl.float32)

        # Load B block: (BLOCK_K, BLOCK_N)
        b_ptrs = B_ptr + k_offsets[:, None] * stride_bk + (offset_bn + tl.arange(0, BLOCK_N))[None, :] * stride_bn
        b_mask = (k_offsets[:, None] < K) & (offset_bn + tl.arange(0, BLOCK_N)[None, :] < N)
        b_block = tl.load(b_ptrs, mask=b_mask, other=0.0)
        b_block = b_block.to(tl.float32)

        # Matrix multiply
        acc += tl.dot(a_block, b_block)

    # Apply row scaling
    # acc is (BLOCK_M, BLOCK_N), scale_vals is (BLOCK_M,)
    acc = acc * scale_vals[:, None]

    # Convert to fp16 and store
    c_ptrs = C_ptr + (offset_am + tl.arange(0, BLOCK_M))[:, None] * stride_cm + (offset_bn + tl.arange(0, BLOCK_N))[None, :] * stride_cn
    c_mask = (offset_am + tl.arange(0, BLOCK_M)[:, None] < M) & (offset_bn + tl.arange(0, BLOCK_N)[None, :] < N)
    tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)