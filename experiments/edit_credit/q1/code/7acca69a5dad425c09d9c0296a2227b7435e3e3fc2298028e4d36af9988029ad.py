import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_partials_kernel(x_ptr, y_ptr, partials_ptr,
                             B, M, N, K,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # each program handles one (batch, m_tile, n_tile) block
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # x is (B, M, K); y is (B, K, N)
    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        x_tile = tl.load(x_base + offs_m[:, None] * K + k_offs[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        y_tile = tl.load(y_base + k_offs[:, None] * N + offs_n[None, :],
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, y_tile)

    # store full (BLOCK_M, BLOCK_N) tile into partials[b, m, n]
    p_base = partials_ptr + pid_b * M * N
    tl.store(p_base + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sum_reduce_kernel(partials_ptr, out_ptr, B, M, N, BLOCK: tl.constexpr):
    # reduce all partials into a single scalar (sum over whole BMM result)
    offs_b = tl.program_id(0)
    offs_m = tl.program_id(1)
    offs_n = tl.program_id(2)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    # loop over n within the (b,m) row chunk handled by this program
    for n0 in range(offs_n * BLOCK, N, BLOCK):
        n_offs = n0 + tl.arange(0, BLOCK)
        n_mask = n_offs < N
        vals = tl.load(partials_ptr + (offs_b * M + offs_m) * N + n_offs,
                       mask=n_mask, other=0.0)
        total += vals
    tl.store(out_ptr, tl.sum(total))


@triton.jit
def _sum_scalar_kernel(vals_ptr, out_ptr, NPROG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # gather contributions from every partial program
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NPROG
    vals = tl.load(vals_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(vals))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        x = x.contiguous()
        y = y.contiguous()
        dev = x.device

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        M_pad = triton.cdiv(M, BLOCK_M)
        N_pad = triton.cdiv(N, BLOCK_N)
        K_pad = triton.cdiv(K, BLOCK_K)

        # pad K to a multiple of BLOCK_K by padding inputs if needed
        if K % BLOCK_K != 0:
            Kp = K_pad * BLOCK_K
            xp = torch.zeros(B, M, Kp, dtype=x.dtype, device=dev)
            xp[:, :, :K] = x
            yp = torch.zeros(B, Kp, N, dtype=y.dtype, device=dev)
            yp[:, :K, :] = y
            x, y, K = xp, yp, Kp
        else:
            Kp = K

        partials = torch.empty((B, M, N), dtype=torch.float32, device=dev)
        grid = (B, M_pad, N_pad)
        _bmm_sum_partials_kernel[grid](x, y, partials, B, M, N, K,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        # now sum partials. Use a single scalar accumulation.
        # Number of element programs: B*M*N elements; we tile n by BLOCK.
        R_BLOCK = 16
        N_prog = triton.cdiv(N, R_BLOCK)
        out = torch.zeros((1,), dtype=torch.float32, device=dev)
        grid2 = (B, M, N_prog)
        _sum_reduce_kernel[grid2](partials, out, B, M, N, BLOCK=R_BLOCK)

        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    B, M, K = 2, 3, 4
    x = torch.randn(B, M, K)
    y = torch.randn(B, K, M)
    ref = torch.sum(torch.bmm(x, y))
    m = ModelNew()
    out = m(x, y)
    print("ref", ref.item(), "out", out.item(), "diff", abs(ref.item() - out.item()))
