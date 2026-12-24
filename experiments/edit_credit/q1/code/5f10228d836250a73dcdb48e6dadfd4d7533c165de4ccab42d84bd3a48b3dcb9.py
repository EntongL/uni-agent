import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    scaled_ptr,
    xS0, xS1, xS2, xS3,
    iS0, iS1, iS2, iS3,
    oS0, oS1, oS2, oS3,
    NS1, NS2, NS3,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total

    # unpack flat output offset (0, s1, s2, s3) into (s0, s1, s2, s3)
    s3 = off % NS3
    t = off // NS3
    s2 = t % NS2
    t = t // NS2
    s1 = t % NS1
    s0 = t // NS1

    # step 1: scale x by 2.0 elementwise (x[i, j, k, l] -> scaled[i, j, k, l])
    x_off = s0 * xS0 + s1 * xS1 + s2 * xS2 + s3 * xS3
    x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    tl.store(scaled_ptr + x_off, x * 2.0, mask=mask)

    # step 2: gather along dim1: out[i, j, k, l] = scaled[i, idx[i, j, k, l], k, l]
    idx_off = s0 * iS0 + s1 * iS1 + s2 * iS2 + s3 * iS3
    idx = tl.load(idx_ptr + idx_off, mask=mask, other=0)
    g_off = s0 * xS0 + idx * xS1 + s2 * xS2 + s3 * xS3
    g = tl.load(scaled_ptr + g_off, mask=mask, other=0.0)

    out_off = s0 * oS0 + s1 * oS1 + s2 * oS2 + s3 * oS3
    tl.store(out_ptr + out_off, g, mask=mask)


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
        scaled = torch.empty_like(x)

        x_stride = x.stride()
        idx_stride = indices.stride()
        out_stride = out.stride()
        odim = x.dim()

        # cumulative products of trailing dims (stride-1 last dim)
        S0 = S1 = S2 = S3 = 1
        for i in range(odim):
            S0 *= out.shape[i]
            if i == 0:
                S1 = S0
            elif i == 1:
                S2 = S0
            elif i == 2:
                S3 = S0
        NS1 = NS2 = NS3 = 1
        for i in range(1, odim):
            NS1 *= out.shape[i]
            if i == 1:
                NS2 = NS1
            elif i == 2:
                NS3 = NS1

        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _mul_gather_kernel[grid](
            x, indices, out, scaled,
            x_stride[0], x_stride[1], x_stride[2], x_stride[3],
            idx_stride[0], idx_stride[1], idx_stride[2], idx_stride[3],
            out_stride[0], out_stride[1], out_stride[2], out_stride[3],
            NS1, NS2, NS3,
            total,
            BLOCK=BLOCK,
        )
        return out
