import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(
    X_ptr, Y_ptr,
    M, K, N, C,
    sec, nd,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    total = M * K * N * C
    mask = offs < total

    # decompose flat out-index r over (out_m, nd, sec, N, C)
    r = offs
    c = r % C
    n = (r // C) % N
    r_in = (r // (N * C)) % sec
    sec_idx = (r // (N * C)) // sec
    out_m = r // (N * C * nd * sec)

    # source row within split section (0..sec-1), then section index (0..nd-1)
    src_row = sec_idx * sec + r_in
    src_lin = ((out_m * K + src_row) * N + n) * C + c

    xv = tl.load(X_ptr + src_lin, mask=mask, other=0.0)
    yv = tl.ceil(xv)
    tl.store(Y_ptr + offs, yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        sec = int(self.split_size_or_sections)
        nd = int(self.num_channels)
        x4 = x.contiguous()
        M, K, N, C = x4.shape
        total = M * K * N * C
        y = torch.empty_like(x4)

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _ceil_split_cat_kernel[grid](
            x4, y,
            M, K, N, C,
            sec, nd,
            BLOCK=BLOCK,
        )
        return y


def get_inputs():
    return [torch.randn(16, 128, 32, 32)]


def get_init_inputs():
    return [32, 1]
