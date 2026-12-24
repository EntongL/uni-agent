import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_sort_kernel(
    x_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    R: tl.constexpr,
):
    """Each program handles one row of the reduced row-block (size M*K).

    Computes repeat_interleave(x, R, dim=D) then stable sort along dim D,
    restricted to that row.  Because repeat_interleave makes every repeated
    block identical, the result equals a stable sort of the original row
    elements along dim D, each repeated R times.

    Output layout:  [M, N, K]  where N = M0 * R  (M0 = original dim-D size)
    Input layout:   [M, M0, K]
    """
    row = tl.program_id(0)
    M0: tl.constexpr = N // R

    k = tl.arange(0, K)
    n = tl.arange(0, N)
    m0 = tl.arange(0, M0)

    # original row elements: value[m0][k], key[m0][k] = (value, m0)
    xk = row * M0 * K + m0[:, None] * K + k[None, :]
    val = tl.load(x_ptr + xk)
    key = val.to(tl.float64) * M0 + m0[:, None].to(tl.float64)

    # sorted keys of the original row (ascending value, stable by source index)
    sorted_key = tl.sort(key)  # [M0, K]

    # output row-block [N, K]: element j = original element (j // R), repeated
    r = n // R
    r = tl.minimum(r, M0 - 1)
    sorted_val = tl.gather(sorted_key, r[:, None].broadcast_to(N, K), axis=0)
    # recover original value: floor(key / M0)
    v = tl.floor(sorted_val / M0).to(tl.float32)

    yk = row * N * K + n[:, None] * K + k[None, :]
    tl.store(out_ptr + yk, v)


def _run(x, repeats, dim, stable):
    x = x.contiguous()
    nd = x.dim()
    M0 = x.size(dim)
    R = repeats
    N = M0 * R
    M = 1
    K = 1
    for i in range(nd):
        if i == dim:
            continue
        if i < dim:
            M *= x.size(i)
        else:
            K *= x.size(i)
    out = torch.empty((M, N, K), device=x.device, dtype=x.dtype)
    _repeat_interleave_sort_kernel[(M,)](x, out, M=M, N=N, K=K, R=R)
    return out.reshape(x.shape[:dim] + (N,) + x.shape[dim + 1:])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        return _run(x, self.repeat_interleave_repeats, self.sort_dim, self.sort_stable)


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
