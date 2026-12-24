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

    offs = tl.arange(0, BLOCK)
    mask = offs < N

    # Gather row values (NaN kept as-is).
    vals = tl.load(x_ptr + pid * N + offs, mask=mask, other=0.0)

    # NaN detection via IEEE-754 bit pattern (avoids tl.math.isnan).
    fbits = vals.to(tl.int32, bitcast=True)
    isnan = ((fbits & 0x7FFFFFFF) > 0x7F800000).to(tl.int32)

    # Stable rank: rank[i] = # { j : (isnan[j],val[j],j) < (isnan[i],val[i],i) }
    isnan_i = isnan[:, None]
    isnan_j = isnan[None, :]
    val_i = vals[:, None]
    val_j = vals[None, :]
    idx_i = offs[:, None].to(tl.float32)
    idx_j = offs[None, :].to(tl.float32)

    jless = (isnan_j < isnan_i) | (
        (isnan_j == isnan_i) & (val_j < val_i)
    ) | (
        (isnan_j == isnan_i) & (val_j == val_i) & (idx_j < idx_i)
    )
    rank = tl.sum(jless.to(tl.int32), axis=0)
    rank = tl.where(mask, rank, 0)

    # out[rank[i]] = i  (scatter index i into position rank[i])
    tl.store(out_ptr + pid * N + rank, offs.to(tl.int32), mask=mask)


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
