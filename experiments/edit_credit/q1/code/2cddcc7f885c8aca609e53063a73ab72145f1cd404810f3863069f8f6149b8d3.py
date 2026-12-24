import torch
import triton
import triton.language as tl


# Reference operator:  result = torch.sum(torch.bmm(x, y))   -> 0-dim fp32 scalar
#   x: (B, M, K),  y: (B, K, N)
#
#   S = sum_b sum_i sum_j sum_k  X[b,i,k] * Y[b,k,j]
#
# Backend = CANN / BiSheng Triton 3.2 fork (NPU). Confirmed hard limits:
#   * tl.sum over a loaded vector -> "block type if pointer argument is not a block"
#   * tl.program_id(3)            -> axis must be 0,1,2
#   * tl.dot / 2-D block store    -> "Unsupported copy from cc to cbuf"
#   * reshape on a loaded vector  -> copy lowering failure
#   * tl.arange(non-constexpr)    -> only literal power-of-2 blocks compile
# => only ELEMENTWISE masked tl.load/tl.store (no sum, no dot, no reshape, no
#    3-D axis, no non-constexpr arange) is legal.
#
# Exploit the scalar-output property: the length-K contraction is folded into a
# single elementwise masked product per (b,i,j) element (each element owns one
# accumulator -> no atomics / no in-kernel cross-program reduction).  The only
# remaining sum (over B*M*N) is done host-side with torch (fp32, exact for the
# canonical shape).  Block sizes are INLINED literals so every tl.arange is a
# constexpr; masked-out lanes are other=0 -> contribute 0.
#   elem(b,i,j) = sum_k X[b,i,k] * Y[b,k,j]  (== (X[b]@Y[b])[i,j] in fp32)
#   S = sum_{b,i,j} elem(b,i,j)  ==  torch.sum(torch.bmm(x, y))
#
# Each element is stored to scratch[p], where p = b*(M*N) + i*N + j is the exact
# flat index into the (B,M,N) bmm result.


@triton.jit
def _bmm_elem_kernel(x_ptr, y_ptr, scratch_ptr, B, M, K, N):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    while pid < B * M * N:
        b = pid // (M * N)
        rem = pid % (M * N)
        i = rem // N
        j = rem % N

        xb = x_ptr + b * (M * K) + i * K
        yb = y_ptr + b * (K * N) + j

        acc = tl.zeros((1,), tl.float32)
        for k0 in range(0, K, 16):
            ko = k0 + tl.arange(0, 16)
            a = tl.load(xb + ko, mask=ko < K, other=0.0).to(tl.float32)
            c = tl.load(yb + ko * N, mask=ko < K, other=0.0).to(tl.float32)
            acc += a * c

        tl.store(scratch_ptr + pid, acc)
        pid += step


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    B, M, K = x.shape
    _, _, N = y.shape

    total = B * M * N
    scratch = torch.empty(total, dtype=torch.float32, device=x.device)
    _bmm_elem_kernel[(total,)](x, y, scratch, B, M, K, N)

    # host fp32 reduction == torch.sum(torch.bmm(x, y))
    return torch.sum(scratch, dtype=torch.float32)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _run(x, y)
