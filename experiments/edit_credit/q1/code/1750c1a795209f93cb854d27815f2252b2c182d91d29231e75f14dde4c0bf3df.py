import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1d(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + pid * n + offs, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0) - 1.0
    tl.store(out_ptr + pid * n + offs, c, mask=mask)


@triton.jit
def _cumsum_sub_nd(x_ptr, out_ptr, n,
                   rd, rd_off, rd_stride,
                   n0, s0,
                   n1, s1,
                   n2, s2,
                   n3, s3,
                   n4, s4,
                   n5, s5,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    # decompose the program index into the leading (pre-reduction) dims
    i5 = pid % n5
    pid = pid // n5
    i4 = pid % n4
    pid = pid // n4
    i3 = pid % n3
    pid = pid // n3
    i2 = pid % n2
    pid = pid // n2
    i1 = pid % n1
    pid = pid // n1
    i0 = pid % n0
    base = i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    addr = base + rd_off + offs * rd_stride
    x = tl.load(x_ptr + addr, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0) - 1.0
    tl.store(out_ptr + addr, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        if x.dim() == 1:
            n = x.shape[0]
            _cumsum_sub1d[(1,)](x, out, n,
                                BLOCK_SIZE=triton.next_power_of_2(max(n, 1)))
            return out

        ndim = x.dim()
        rd = self.dim
        n = x.shape[rd]
        rd_off = 0
        for d in range(ndim):
            rd_off += (rd // (d + 1)) * x.stride(d)
        rd_stride = x.stride(rd)

        lead = [d for d in range(ndim) if d != rd]
        n0 = x.shape[lead[0]] if len(lead) > 0 else 1
        n1 = x.shape[lead[1]] if len(lead) > 1 else 1
        n2 = x.shape[lead[2]] if len(lead) > 2 else 1
        n3 = x.shape[lead[3]] if len(lead) > 3 else 1
        n4 = x.shape[lead[4]] if len(lead) > 4 else 1
        n5 = x.shape[lead[5]] if len(lead) > 5 else 1
        s0 = x.stride(lead[0]) if len(lead) > 0 else 0
        s1 = x.stride(lead[1]) if len(lead) > 1 else 0
        s2 = x.stride(lead[2]) if len(lead) > 2 else 0
        s3 = x.stride(lead[3]) if len(lead) > 3 else 0
        s4 = x.stride(lead[4]) if len(lead) > 4 else 0
        s5 = x.stride(lead[5]) if len(lead) > 5 else 0
        total = n0 * n1 * n2 * n3 * n4 * n5
        _cumsum_sub_nd[(total,)](
            x, out, n, rd, rd_off, rd_stride,
            n0, s0, n1, s1, n2, s2, n3, s3, n4, s4, n5, s5,
            BLOCK_SIZE=triton.next_power_of_2(max(n, 1)))
        return out
