import torch
import torch.nn as nn
import triton
import triton.language as tl


# Kernel: elementwise isinf over the squeezed logical 2D layout.
# Squeezed logical tensor is (M, N) contiguous. out[i, j] = isinf(src[i, j]).
# flat = i * N + j indexes both src (viewed M,N) and out (viewed M,N).
@triton.jit
def _squeeze_isinf_2d_kernel(
    src_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    flat = offs_m[:, None] * N + offs_n[None, :]
    mask = (m_mask[:, None] & n_mask[None, :])

    vals = tl.load(src_ptr + flat, mask=mask, other=0.0)
    # isinf: value equals +inf or -inf. Use comparison against infinities built
    # from the dtype so it is dtype-generic (fp16/bf16/fp32/fp64).
    pos_inf = tl.full((), float("inf"), dtype=vals.dtype)
    neg_inf = -pos_inf
    isinf_res = (vals == pos_inf) | (vals == neg_inf)
    tl.store(out_ptr + flat, isinf_res, mask=mask)


def _squeezed_shape(shape):
    """Mimic torch.squeeze(x) with no dims: drop every size-1 dim."""
    out = [d for d in shape if d != 1]
    if len(out) == 0:
        out = [1]
    return tuple(out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sq_shape = _squeezed_shape(tuple(x.shape))
        x_c = x.contiguous()

        # Collapse squeezed logical tensor to a 2D (M, N) problem.
        if len(sq_shape) == 0:
            M, N = 1, 1
        elif len(sq_shape) == 1:
            M, N = sq_shape[0], 1
        elif len(sq_shape) == 2:
            M, N = sq_shape[0], sq_shape[1]
        else:
            M = 1
            for d in sq_shape[:-1]:
                M = M * d
            N = sq_shape[-1]

        total_elements = M * N
        out = torch.empty(sq_shape, device=x.device, dtype=torch.bool)

        # Dropped squeeze dims are all size 1 and tensor is contiguous, so a
        # row-major (M, N) view shares identical flat ordering with x_c.
        try:
            x_view = x_c.view(M, N)
            xsrc = x_view
        except RuntimeError:
            xsrc = x_c.reshape(M, N)
        out2d = out.view(M, N)

        if total_elements == 0:
            return out

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _squeeze_isinf_2d_kernel[grid](
            xsrc, out2d,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
