import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    # Load entire row into registers
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + offs)

    # Compute median using selection: find k-th smallest
    # For N even: median = (a[N/2-1] + a[N/2]) / 2 where a is sorted
    # Use the approach: for each element, compute how many elements are smaller
    # Then the element with exactly N/2-1 smaller elements is a[N/2-1]
    # and the element with exactly N/2 smaller elements is a[N/2]

    # Build comparison matrix in chunks to limit register pressure
    # N=128, so we compare each element against all others
    # smaller_count[i] = sum_j (vals[j] < vals[i])
    # Do it as: for each i, count how many vals[j] < vals[i]
    # This is a 128x128 comparison which might be too large
    # Instead, do it in two halves

    half = N // 2  # 64

    # Count elements in first half that are less than each element
    offs_h = tl.arange(0, half)
    first_half = tl.load(x_ptr + row * N + offs_h)
    second_half = tl.load(x_ptr + row * N + half + offs_h)

    # For each element in first_half, count how many in first_half are less
    # and how many in second_half are less
    # fh_count[i] = num elements in first_half less than first_half[i]
    #               + num elements in second_half less than first_half[i]
    # sh_count[i] = num elements in first_half less than second_half[i]
    #               + num elements in second_half less than second_half[i]

    # first_half vs first_half: half x half = 64x64
    fh_fh = (first_half[None, :] < first_half[:, None]).to(tl.int32)
    fh_count_fh = tl.sum(fh_fh, axis=1)  # shape (half,)

    # first_half vs second_half: half x half = 64x64
    fh_sh = (second_half[None, :] < first_half[:, None]).to(tl.int32)
    fh_count_sh = tl.sum(fh_sh, axis=1)  # shape (half,)

    # second_half vs first_half: half x half = 64x64
    sh_fh = (first_half[None, :] < second_half[:, None]).to(tl.int32)
    sh_count_fh = tl.sum(sh_fh, axis=1)  # shape (half,)

    # second_half vs second_half: half x half = 64x64
    sh_sh = (second_half[None, :] < second_half[:, None]).to(tl.int32)
    sh_count_sh = tl.sum(sh_sh, axis=1)  # shape (half,)

    # Total rank for each element
    fh_rank = fh_count_fh + fh_count_sh  # rank within full array for first_half elements
    sh_rank = sh_count_fh + sh_count_sh  # rank within full array for second_half elements

    k1 = half - 1  # 63
    k2 = half      # 64

    # Find element with rank k1
    val_k1_from_fh = tl.sum(tl.where(fh_rank == k1, first_half, 0.0))
    val_k1_from_sh = tl.sum(tl.where(sh_rank == k1, second_half, 0.0))
    val_k1 = val_k1_from_fh + val_k1_from_sh

    # Find element with rank k2
    val_k2_from_fh = tl.sum(tl.where(fh_rank == k2, first_half, 0.0))
    val_k2_from_sh = tl.sum(tl.where(sh_rank == k2, second_half, 0.0))
    val_k2 = val_k2_from_fh + val_k2_from_sh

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
        _median_tanh_kernel[(x.shape[0],)](x, out, N=N)
        return out
