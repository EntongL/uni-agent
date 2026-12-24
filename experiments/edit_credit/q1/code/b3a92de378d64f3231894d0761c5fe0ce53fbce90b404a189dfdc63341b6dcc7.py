import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + offs)

    offs_h = tl.arange(0, HALF)
    first_half = tl.load(x_ptr + row * N + offs_h)
    second_half = tl.load(x_ptr + row * N + HALF + offs_h)

    # Rank computation using 64x64 comparison matrices
    fh_fh = (first_half[None, :] < first_half[:, None]).to(tl.int32)
    fh_count_fh = tl.sum(fh_fh, axis=1)

    fh_sh = (second_half[None, :] < first_half[:, None]).to(tl.int32)
    fh_count_sh = tl.sum(fh_sh, axis=1)

    sh_fh = (first_half[None, :] < second_half[:, None]).to(tl.int32)
    sh_count_fh = tl.sum(sh_fh, axis=1)

    sh_sh = (second_half[None, :] < second_half[:, None]).to(tl.int32)
    sh_count_sh = tl.sum(sh_sh, axis=1)

    fh_rank = fh_count_fh + fh_count_sh
    sh_rank = sh_count_fh + sh_count_sh

    k1 = HALF - 1
    k2 = HALF

    val_k1 = tl.sum(tl.where(fh_rank == k1, first_half, 0.0)) + tl.sum(tl.where(sh_rank == k1, second_half, 0.0))
    val_k2 = tl.sum(tl.where(fh_rank == k2, first_half, 0.0)) + tl.sum(tl.where(sh_rank == k2, second_half, 0.0))

    median = (val_k1 + val_k2) / 2.0
    result = tl.math.tanh(median)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        HALF = N // 2
        _median_tanh_kernel[(x.shape[0],)](x, out, N=N, HALF=HALF)
        return out
