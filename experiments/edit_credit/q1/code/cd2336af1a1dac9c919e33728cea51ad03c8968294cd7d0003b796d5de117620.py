import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr,
                             M, N,
                             BM: tl.constexpr, BT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)

    m_base = pid_m * BM
    t_base = pid_t * BT

    offs_m = m_base + tl.arange(0, BM)
    m_mask = offs_m < M

    # transposed[m, t] = x[t, m]; out[m, t] = sum_{s<=t} x[s, m]
    # scan over t with running carry + in-tile masked cumsum.
    offs_t = t_base + tl.arange(0, BT)
    carry = tl.zeros((BM,), dtype=x_ptr.dtype.element_ty)
    acc = tl.zeros((BM, BT), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, N, BT):
        tm = offs_t < N
        xt = tl.load(x_ptr + offs_t[:, None] * M + offs_m[None, :],
                     mask=(tm[:, None] & m_mask[None, :]), other=0.0)
        col = tl.sum(xt, axis=0)
        tile_cum = tl.cumsum(xt, axis=0)
        acc += tile_cum + carry[None, :]
        offs_t += BT
        carry += col

    offs_t_static = t_base + tl.arange(0, BT)
    t_mask = offs_t_static < N
    tl.store(out_ptr + offs_m[:, None] * N + offs_t_static[None, :], acc,
             mask=m_mask[:, None] & t_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BM = min(triton.next_power_of_2(M), 128)
        BT = min(triton.next_power_of_2(N), 128)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BT))
        _transpose_cumsum_kernel[grid](x, out, M, N, BM=BM, BT=BT)
        return out
