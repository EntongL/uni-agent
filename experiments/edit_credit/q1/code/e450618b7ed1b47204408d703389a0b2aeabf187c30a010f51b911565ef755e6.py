import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # One program per row (last dim has length N).
    pid = tl.program_id(0)

    # Stable rank via scalar gathers: for each i count j such that
    # (isnan[j], val[j], j) < (isnan[i], val[i], i).
    for i in tl.range(0, N):
        vi = tl.load(x_ptr + pid * N + i)
        fbits_i = vi.to(tl.int32, bitcast=True)
        isnan_i = ((fbits_i & 0x7FFFFFFF) > 0x7F800000).to(tl.int32)

        cnt = 0
        for j in tl.range(0, N):
            vj = tl.load(x_ptr + pid * N + j)
            fbits_j = vj.to(tl.int32, bitcast=True)
            isnan_j = ((fbits_j & 0x7FFFFFFF) > 0x7F800000).to(tl.int32)

            a = (isnan_j < isnan_i) | (
                (isnan_j == isnan_i) & (vj < vi)
            ) | (
                (isnan_j == isnan_i) & (vj == vi) & (j < i)
            )
            cnt += a.to(tl.int32)

        tl.store(out_ptr + pid * N + cnt, i)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        orig_shape = x.shape
        ndim = x.dim()
        last = orig_shape[-1] if ndim >= 1 else 1
        flat = x.reshape(-1, last) if ndim >= 1 else x.reshape(1, 1)
        M = flat.shape[0]
        N = flat.shape[1]

        dev = x.device
        idx = torch.empty((M, N), dtype=torch.int32, device=dev)

        BLOCK = triton.next_power_of_2(N)
        grid = (M,)
        _argsort_kernel[grid](
            flat,
            idx,
            N,
            BLOCK=BLOCK,
            num_warps=4,
        )

        idx = idx.reshape(orig_shape)

        arange_tensor = torch.arange(
            self.arange_start, self.arange_end, self.arange_step, device=dev
        )
        return arange_tensor[idx]
