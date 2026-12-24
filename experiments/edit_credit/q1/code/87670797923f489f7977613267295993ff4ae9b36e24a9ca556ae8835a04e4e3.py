import torch
import triton
import triton.language as tl


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, KV,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KV: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load x tile
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # Apply SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x_tile / (1.0 + tl.exp(-x_tile))

    # Load values and check isin
    # For each element in silu_x, check if it equals any value in VALUES
    # VALUES has KV elements
    found = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)

    for kv_start in range(0, KV, BLOCK_KV):
        offs_kv = kv_start + tl.arange(0, BLOCK_KV)
        mask_kv = offs_kv < KV
        vals = tl.load(VALUES_ptr + offs_kv, mask=mask_kv, other=0.0)
        # Compare: silu_x[m,n] == vals[kv] for any kv
        # Shape: (BLOCK_M, BLOCK_N, BLOCK_KV)
        eq = (silu_x[:, :, None] == vals[None, None, :])
        # Reduce over KV dimension
        found_kv = tl.max(eq.to(tl.int1), axis=2)
        found = found | found_kv

    # Store result as bool (int8)
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, found.to(tl.int8), mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = torch.nn.SiLU()
        self.values = torch.nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        KV = values.shape[0]
        x_contig = x.contiguous()
        values_contig = values.contiguous()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_KV = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_isin_kernel[grid](
            x_contig, values_contig, out,
            M, N, KV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_KV=BLOCK_KV,
        )
        return out
