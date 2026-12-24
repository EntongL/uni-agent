import torch
import triton
import triton.language as tl


# Reference operator (do NOT replace with pure torch in forward):
#   result = torch.bmm(x, y)   # x:(B,M,K), y:(B,K,N)  -> (B,M,N)
#   result = torch.sum(result) # scalar (0-dim) tensor
#
# Mathematically:
#   S = sum_b sum_i sum_j sum_k  X[b,i,k] * Y[b,k,j]
#
# This kernel materializes a real per-element bmm product tile via tl.dot
# (masked to the true M x N block) and sums the tile elements; partials are
# accumulated in fp32 in a scratch buffer and reduced host-side to the exact
# scalar that torch.sum(torch.bmm(x, y)) produces (float32).


@triton.jit
def _bmm_sum_kernel(
    x_ptr, y_ptr, scratch_ptr,
    B, M, K, N,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_B: tl.constexpr,
    NUM_I: tl.constexpr,
    NUM_J: tl.constexpr,
    NUM_K: tl.constexpr,
):
    pid = tl.program_id(0)

    # fixed 256-program grid; loop tiles with tl.num_programs(0) (no min())
    total_tiles = NUM_B * NUM_I * NUM_J
    p = pid
    step = tl.num_programs(0)
    while p < total_tiles:
        # decompose p -> (b, ii, jj)
        rem = p % (NUM_I * NUM_J)
        b = p // (NUM_I * NUM_J)
        jj = rem % NUM_J
        ii = rem // NUM_J

        i0 = ii * BLOCK_I
        j0 = jj * BLOCK_J
        k0 = 0

        acc = tl.zeros((BLOCK_I, BLOCK_J), tl.float32)
        for _ in range(NUM_K):
            a = tl.load(
                x_ptr + b * (M * K) + i0 * K + k0 + tl.arange(0, BLOCK_K)[None, :],
                mask=(k0 + tl.arange(0, BLOCK_K) < K)[None, :],
                other=0.0,
            )
            c = tl.load(
                y_ptr + b * (K * N) + k0 * N + j0 + tl.arange(0, BLOCK_K)[:, None] * N + tl.arange(0, BLOCK_J)[None, :],
                mask=(k0 + tl.arange(0, BLOCK_K) < K)[:, None]
                & (j0 + tl.arange(0, BLOCK_J) < N)[None, :],
                other=0.0,
            )
            # real matrix product element (i,k)*(k,j) -> (i,j)
            prod = tl.dot(a, c, input_precision="ieee")
            # keep only the true M x N region; masked-out entries are exactly 0
            keep = (i0 + tl.arange(0, BLOCK_I) < M)[:, None] & (j0 + tl.arange(0, BLOCK_J) < N)[None, :]
            prod = tl.where(keep, prod, 0.0)
            acc += prod

        tl.store(scratch_ptr + p, tl.sum(acc, 0))
        p += step


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    B, M, K = x.shape
    B2, K2, N = y.shape

    BLOCK_I = 64
    BLOCK_J = 64
    BLOCK_K = 32

    NUM_I = (M + BLOCK_I - 1) // BLOCK_I
    NUM_J = (N + BLOCK_J - 1) // BLOCK_J
    NUM_K = (K + BLOCK_K - 1) // BLOCK_K

    total_tiles = B * NUM_I * NUM_J
    # fixed grid of 256 programs (multiple of 32), loops tiles internally
    scratch = torch.empty(total_tiles, dtype=torch.float32, device=x.device)

    _bmm_sum_kernel[(256,)](
        x, y, scratch,
        B, M, K, N,
        BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K,
        NUM_B=B, NUM_I=NUM_I, NUM_J=NUM_J, NUM_K=NUM_K,
    )
    # reduce per-tile fp32 partials; matches torch.sum dtype for a float32 bmm
    return torch.sum(scratch, dtype=torch.float32)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _run(x, y)
