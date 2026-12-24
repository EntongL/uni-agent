import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, res_ptr,
                    B, M, N, K, n_entries,
                    NP: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)

    local = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)

    for idx in tl.range(pid, n_entries, total):
        b = idx // (M * N)
        r = idx % (M * N)
        m = r // N
        n = r % N

        base_x = x_ptr + b * M * K + m * K
        base_y = y_ptr + b * K * N + n

        acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
        k_off = tl.arange(0, BK)
        for k0 in tl.range(0, K, BK):
            x_tile = tl.load(base_x + k0 + k_off)
            y_tile = tl.load(base_y + (k0 + k_off) * N)
            acc += tl.sum(x_tile * y_tile)
        local += acc

    tl.atomic_add(res_ptr + tl.arange(0, 1), local)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        res = torch.zeros((1,), device=x.device, dtype=x.dtype)
        n_entries = B * M * N
        NP = 256
        _bmm_sum_kernel[(NP,)](x, y, res, B, M, N, K, n_entries,
                               NP=NP, BK=16)

        return res.reshape(())
