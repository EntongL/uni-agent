import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_dim1_kernel(
    XPtr, OutPtr,
    M, N,
    clip_value,
    BLOCK_N: tl.constexpr,
):
    # Reduce over dim 1 (columns). Each program handles one row.
    row = tl.program_id(0)
    x_base = XPtr + row * N
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=XPtr.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_N):
        cur = start + offs_n
        m = cur < N
        x = tl.load(x_base + cur, mask=m, other=0.0)
        x = tl.minimum(tl.maximum(x, 0.0), clip_value)
        acc += x
    res = tl.sum(acc) / N.to(XPtr.dtype.element_ty)
    tl.store(OutPtr + row, res)


@triton.jit
def _clip_mean_dim0_kernel(
    XPtr, OutPtr,
    M, N,
    clip_value,
    BLOCK_M: tl.constexpr,
):
    # Reduce over dim 0 (rows). Each program handles one column.
    col = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=XPtr.dtype.element_ty)
    for start in tl.range(0, M, BLOCK_M):
        cur = start + offs_m
        m = cur < M
        x = tl.load(XPtr + cur * N + col, mask=m, other=0.0)
        x = tl.minimum(tl.maximum(x, 0.0), clip_value)
        acc += x
    res = tl.sum(acc) / M.to(XPtr.dtype.element_ty)
    tl.store(OutPtr + col, res)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        x = x.contiguous()
        clip_value = float(self.clip_value)
        mean_value = int(self.mean_value)
        dtype = x.dtype

        if x.dim() == 2:
            M, N = x.shape
            if mean_value == 1 or mean_value == -1:
                out = torch.empty((M,), device=x.device, dtype=dtype)
                BLOCK_N = max(16, triton.next_power_of_2(N))
                _clip_mean_dim1_kernel[(M,)](
                    x, out, M, N, clip_value,
                    BLOCK_N=BLOCK_N,
                )
                return out
            else:
                # mean over dim 0
                out = torch.empty((N,), device=x.device, dtype=dtype)
                BLOCK_M = max(16, triton.next_power_of_2(M))
                _clip_mean_dim0_kernel[(N,)](
                    x, out, M, N, clip_value,
                    BLOCK_M=BLOCK_M,
                )
                return out
        else:
            # Generic fallback path: reduce over arbitrary dim via reshape to 2D.
            # Move reduction dim to last, flatten rest.
            xd = x.movedim(mean_value, -1)
            red_size = xd.shape[-1]
            lead_shape = xd.shape[:-1]
            lead_numel = 1
            for s in lead_shape:
                lead_numel *= int(s)
            xd2 = xd.reshape(lead_numel, red_size)
            M2, N2 = xd2.shape
            out2 = torch.empty((M2,), device=x.device, dtype=dtype)
            BLOCK_N = max(16, triton.next_power_of_2(N2))
            _clip_mean_dim1_kernel[(M2,)](
                xd2, out2, M2, N2, clip_value,
                BLOCK_N=BLOCK_N,
            )
            # out2 shape (lead_numel,). Original output shape: x.shape with dim mean_value removed.
            out_shape = list(x.shape)
            out_shape.pop(mean_value if mean_value >= 0 else x.dim() + mean_value)
            # out2 is arranged with reduction dim removed at the end position of movedim result.
            # movedim put reduction dim last; removing it from lead gives out_shape in original order?
            # Reconstruct: result of mean over mean_value has shape out_shape.
            # xd2 rows correspond to lead_shape ordering after movedim. Need to permute back.
            # Simpler: compute via movedim inverse. Build full out then reshape.
            full = out2.reshape(lead_shape)
            # full has shape lead_shape which is x.shape with mean_value moved to last then removed
            # => order of dims = original dims except mean_value, in movedim order.
            # We need original out_shape order. Inverse permutation:
            # movedim(mean_value, -1) permutation on d dims.
            d = x.dim()
            src = mean_value if mean_value >= 0 else d + mean_value
            # perm that movedim applied: new index i -> old index
            # after movedim(src, d-1): the last axis is src, others keep relative order
            others = [i for i in range(d) if i != src]
            # full axes correspond to others (in that order). out_shape axes are others in original order too.
            # Actually out_shape = [x.shape[i] for i in others] as well. So full already matches out_shape order.
            return full.reshape(out_shape)
