import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_gather_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    xnumel,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Triton implementation of the reference operator dataflow:

        y = torch.expm1(x)                       # elementwise
        c0, c1 = torch.meshgrid(arange(M), arange(N), indexing="ij")
        out = y[c0, c1]                          # advanced gather

    c0[i, j] = i and c1[i, j] = j, so out[i, j] = expm1(y_flat[i * N + j]).
    The gather source coordinate is materialised from the arange-derived meshgrid
    coordinate tensors (c0, c1) rather than assumed, mirroring the reference.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mmask = rm < M
    nmask = rn < N
    mask2d = mmask[:, None] & nmask[None, :]

    # meshgrid coordinate tensors (indexing="ij"):
    #   c0[i, j] = i  (arange(M) broadcast along rows)
    #   c1[i, j] = j  (arange(N) broadcast along cols)
    c0 = rm[:, None] + tl.zeros((BLOCK_M, BLOCK_N), dtype=rm.dtype)
    c1 = rn[None, :] + tl.zeros((BLOCK_M, BLOCK_N), dtype=rn.dtype)

    # advanced-index flat source: y[c0, c1] -> flat[c0 * N + c1]
    src_flat = c0 * N + c1
    read_mask = mask2d & (src_flat < xnumel)

    xv = tl.load(x_ptr + src_flat, mask=read_mask, other=0.0)
    yv = tl.exp(xv) - 1.0  # expm1

    # store to out[i, j] at flat i * N + j
    dst_flat = rm[:, None] * N + rn[None, :]
    tl.store(out_ptr + dst_flat, yv, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = tuple(int(s) for s in input_shape)

    def forward(self, x):
        x = x.contiguous()
        sl = list(self.input_shape)
        if len(sl) >= 2:
            M = sl[0]
            N = sl[1]
        elif len(sl) == 1:
            M, N = sl[0], 1
        else:
            M, N = 1, 1

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        xnumel = x.numel()

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _expm1_gather_kernel[grid](
            x_flat,
            out_flat,
            M,
            N,
            xnumel,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
