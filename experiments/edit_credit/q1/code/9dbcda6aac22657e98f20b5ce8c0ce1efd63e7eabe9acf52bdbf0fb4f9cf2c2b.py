import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    S0, S1, S2, S3,
    xS0, xS1, xS2, xS3,
    idxS0, idxS1, idxS2, idxS3,
    NS1, NS2, NS3,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = NS1 * NS2 * NS3
    total = total.to(tl.int64)
    mask = offs < total

    # unpack flat output offset (0, s1, s2, s3) into (s0, s1, s2, s3)
    s3 = offs % NS3
    tmp = offs // NS3
    s2 = tmp % NS2
    tmp = tmp // NS2
    s1 = tmp % NS1
    s0 = tmp // NS1

    # index tensor element (same shape as output, stride-1 in last dim)
    idx_off = s0 * idxS0 + s1 * idxS1 + s2 * idxS2 + s3 * idxS3
    idx = tl.load(idx_ptr + idx_off, mask=mask, other=0).to(tl.int64)

    # source x element: same s0, gathered s1=idx, same s2, s3
    x_off = s0 * xS0 + idx * xS1 + s2 * xS2 + s3 * xS3
    x = tl.load(x_ptr + x_off, mask=mask, other=0.0)

    out_off = s0 * S0 + s1 * S1 + s2 * S2 + s3 * S3
    tl.store(out_ptr + out_off, x * 2.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices)
        if out.numel() == 0:
            return out

        x_shape = x.shape
        x_stride = x.stride()
        idx_shape = indices.shape
        idx_stride = indices.stride()
        odim = x.dim()

        S0 = S1 = S2 = S3 = 1
        for i in range(odim):
            S0 *= idx_shape[i]
            if i == 0:
                S1 = S0
            elif i == 1:
                S2 = S0
            elif i == 2:
                S3 = S0

        NS1 = NS2 = NS3 = 1
        for i in range(1, odim):
            NS1 *= idx_shape[i]
            if i == 1:
                NS2 = NS1
            elif i == 2:
                NS3 = NS1

        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _mul_gather_kernel[grid](
            x, indices, out,
            S0, S1, S2, S3,
            x_stride[0], x_stride[1], x_stride[2], x_stride[3],
            idx_stride[0], idx_stride[1], idx_stride[2], idx_stride[3],
            NS1, NS2, NS3,
            total,
            BLOCK=BLOCK,
        )
        return out
