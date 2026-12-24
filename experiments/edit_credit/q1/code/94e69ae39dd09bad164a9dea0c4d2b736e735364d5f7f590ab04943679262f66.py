import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(
    x_ptr, out_ptr,
    C, D, K,
    cd,
    BM: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_k = tl.program_id(2)
    b = tl.program_id(3)

    offs_c = pid_c * BM + tl.arange(0, BM)
    offs_d = pid_d * BD + tl.arange(0, BD)
    offs_k = pid_k * BK + tl.arange(0, BK)

    mask_c = offs_c < C
    mask_d = offs_d < D
    mask_k = offs_k < K
    mask3 = mask_c[:, None, None] & mask_d[None, :, None] & mask_k[None, None, :]

    base = b * (C * D * K)

    if cd == 1:
        # out[b,c,d,k] = ceil(x[b,c,d,k])   (identity layout)
        o_off = base + offs_c[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        val = tl.load(x_ptr + o_off, mask=mask3)
        val = tl.ceil(val)
        tl.store(out_ptr + o_off, val, mask=mask3)
    elif cd == 0:
        # out[b,c,d,k] = ceil(x[b, d*(c%S)+d, d, k]); S = D
        S = D
        m1 = offs_d * (offs_c % S) + offs_d
        x_off = base + m1[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        val = tl.load(x_ptr + x_off, mask=mask3)
        val = tl.ceil(val)
        o_off = base + offs_c[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        tl.store(out_ptr + o_off, val, mask=mask3)
    elif cd == 2:
        # out[b,c,d,k] = ceil(x[b, d*(c%S)+c, d, k]); S = C//D
        S = C // D
        m1 = offs_d * (offs_c % S) + offs_c
        x_off = base + m1[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        val = tl.load(x_ptr + x_off, mask=mask3)
        val = tl.ceil(val)
        o_off = base + offs_c[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        tl.store(out_ptr + o_off, val, mask=mask3)
    else:
        # cd == 3: out[b,c,d,k] = ceil(x[b, c*(d%S)+c, d, k]); S = D
        S = D
        m1 = offs_c * (offs_d % S) + offs_c
        x_off = base + m1[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        val = tl.load(x_ptr + x_off, mask=mask3)
        val = tl.ceil(val)
        o_off = base + offs_c[:, None, None] * (D * K) + offs_d[None, :, None] * K + offs_k[None, None, :]
        tl.store(out_ptr + o_off, val, mask=mask3)


def _launch(x, split_size, num_channels):
    B, C, D, K = x.shape
    cd = num_channels
    xcontig = x.contiguous()
    out = torch.empty_like(xcontig)
    BM, BD, BK = 16, 16, 32
    grid = (triton.cdiv(C, BM), triton.cdiv(D, BD), triton.cdiv(K, BK), B)
    _ceil_split_cat_kernel[grid](
        xcontig, out,
        C, D, K,
        cd,
        BM=BM, BD=BD, BK=BK,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        if x.dim() != 4:
            x = torch.ceil(x)
            x = torch.split(x, self.split_size_or_sections, dim=1)
            x = torch.cat(x, dim=self.num_channels)
            return x
        return _launch(x, self.split_size_or_sections, self.num_channels)
