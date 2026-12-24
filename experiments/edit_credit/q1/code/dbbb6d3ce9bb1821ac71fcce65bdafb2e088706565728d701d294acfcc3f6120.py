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

    # Build a stable, NaN-tolerant key: (is_nan, value, index).
    # is_nan is the dominant key so NaNs sort last (matching torch.argsort
    # default, which is not stable and places NaNs at the end).
    isnan = tl.math.isnan(vals).to(tl.int32)
    key = isnan * 2147483647 + vals.to(tl.int32) + offs
    key = tl.where(mask, key, 2147483647)

    # Stable rank: rank[i] = # { j : key[j] < key[i] } + # { j : key[j] == key[i] and j < i }
    # Broadcast over a [i, j] tile.
    key_i = key[:, None]
    key_j = key[None, :]
    less = (key_j < key_i).to(tl.int32)
    equal = (key_j == key_i).to(tl.int32)
    offs_j = offs[None, :]
    offs_i = offs[:, None]
    stable = (offs_j < offs_i).to(tl.int32)
    rank = tl.sum(less + equal * stable, axis=0)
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
