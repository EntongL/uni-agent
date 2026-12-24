import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_dim1_kernel(
    XPtr, OutPtr,
    M, N,          # X shape (M, N), reduce along dim 1 -> output (M,)
    clip_value,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = XPtr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    acc = tl.zeros((BLOCK_N,), dtype=XPtr.dtype.element_ty)
    cnt = tl.zeros((BLOCK_N,), dtype=XPtr.dtype.element_ty)
    # loop tiles across N in case N > BLOCK_N
    for start in tl.range(0, N, BLOCK_N):
        col = start + offs
        msk = col < N
        x = tl.load(base + col, mask=msk, other=0.0)
        x = tl.maximum(x, 0.0)
        x = tl.minimum(x, clip_value.to(x.dtype))
        acc += tl.where(msk, x, 0.0)
        cnt += tl.where(msk, 1.0, 0.0)
    # sum over the BLOCK_N vector
    total = tl.sum(acc, axis=0)
    nvalid = tl.sum(cnt, axis=0).to(acc.dtype)
    res = total / nvalid
    tl.store(OutPtr + row, res)


@triton.jit
def _clip_mean_dim0_kernel(
    XPtr, OutPtr,
    M, N,          # X shape (M, N), reduce along dim 0 -> output (N,)
    clip_value,
    BLOCK_M: tl.constexpr,
):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=XPtr.dtype.element_ty)
    cnt = tl.zeros((BLOCK_M,), dtype=XPtr.dtype.element_ty)
    for start in tl.range(0, M, BLOCK_M):
        rw = start + offs
        msk = rw < M
        x = tl.load(XPtr + rw * N + col, mask=msk, other=0.0)
        x = tl.maximum(x, 0.0)
        x = tl.minimum(x, clip_value.to(x.dtype))
        acc += tl.where(msk, x, 0.0)
        cnt += tl.where(msk, 1.0, 0.0)
    total = tl.sum(acc, axis=0)
    nvalid = tl.sum(cnt, axis=0).to(acc.dtype)
    res = total / nvalid
    tl.store(OutPtr + col, res)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        clip_value = float(self.clip_value)
        mean_value = int(self.mean_value)
        x = x.contiguous()

        # Determine output shape and reduction layout for general ndim.
        shape = list(x.shape)
        red = mean_value % x.dim()
        out_shape = [s for i, s in enumerate(shape) if i != red]
        nred = shape[red]

        # For the tested 2D operator path, dispatch to the tuned kernels.
        if x.dim() == 2:
            M, N = x.shape
            if red == 1:
                out = torch.empty((M,), device=x.device, dtype=x.dtype)
                BLOCK_N = min(triton.next_power_of_2(N), 1024)
                _clip_mean_dim1_kernel[(M,)](
                    x, out, M, N, clip_value, BLOCK_N=BLOCK_N,
                )
                return out
            else:  # red == 0
                out = torch.empty((N,), device=x.device, dtype=x.dtype)
                BLOCK_M = min(triton.next_power_of_2(M), 1024)
                _clip_mean_dim0_kernel[(N,)](
                    x, out, M, N, clip_value, BLOCK_M=BLOCK_M,
                )
                return out

        # Fallback general path: keep operator math in Triton via reshape to 2D.
        # Move reduction dim to last, flatten leading dims into rows.
        x_moved = torch.movedim(x, red, -1).contiguous()
        lead_num = 1
        for i, s in enumerate(x_moved.shape[:-1]):
            lead_num *= s
        R = x_moved.shape[-1]
        flat = x_moved.reshape(lead_num, R)
        out_flat = torch.empty((lead_num,), device=x.device, dtype=x.dtype)
        BLOCK_R = min(triton.next_power_of_2(R), 1024)
        _clip_mean_dim1_kernel[(lead_num,)](
            flat, out_flat, lead_num, R, clip_value, BLOCK_R=BLOCK_R,
        )
        out = out_flat.reshape(out_shape)
        return out
