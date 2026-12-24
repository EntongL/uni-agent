import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference Model):
#   x2 = torch.unsqueeze(x, self.dim)          # add a size-1 axis at self.dim
#   x2 = torch.all(x2, dim=self.dim)           # reduce that size-1 axis -> bool
#   return x2                                  # identical in shape/value to x
#
# torch.all(x, dim) == bool(x).dim == bool(any_nonzero(x, dim)) == bool(max|x|)
# so for the returned tensor value == 0 exactly when every element of the row
# is zero, else value == 1.  A single Triton kernel loads each row once, computes
# any_nonzero == max(sum(row), min(row)) and stores it.  (zero row -> 0; any
# nonzero row -> max>0 and min>0 -> >0.)  No host-side reduction / cast / copy.
# ---------------------------------------------------------------------------


def _get_max_int(dtype):
    """Largest integer value representable in dtype (as a Python int)."""
    bits = 32 if dtype in (torch.int64, torch.float32) else 16
    return (1 << (bits - 1)) - 1


def _get_min_int(dtype):
    bits = 32 if dtype in (torch.int64, torch.float32) else 16
    return -(1 << (bits - 1))


def _get_fp_min(dtype):
    if dtype in (torch.float64, torch.float32):
        return float("-inf")
    return -3.4028234663852886e38  # smallest (finite) fp16 magnitude


@triton.jit
def _unsq_all_kernel(
    X,                       # 2D row-major view: [M, J], contiguous inner
    OUT,                     # 1D int8: [M]
    M,                       # rows
    J,                       # cols (runtime)
    MAX_INT,                 # tl.constexpr
    MIN_INT,                 # tl.constexpr
    FP_MIN,                  # tl.constexpr
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= M:
        return

    offs = tl.arange(0, BLOCK_SIZE)
    base = X + pid * J + offs
    mask = offs < J
    raw = tl.load(base, mask=mask, other=0)

    s = tl.sum(raw, axis=0)
    mx = tl.max(raw, axis=0)
    mn = tl.min(raw, axis=0)

    if (MAX_INT == -1):                       # unsigned dtype: zero => 0, any nonzero => >0
        val = mx
    else:
        val = tl.where((s > 0) & (mn > FP_MIN), mx, 0)   # any_nonzero(row) -> 1 else 0

    val = val.to(tl.int8)
    tl.store(OUT + pid, val)


@triton.jit
def _fill_kernel(P, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(P + offs, 0, mask=offs < M)


def _is_signed(dtype):
    return dtype in (
        torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_strided(x, tuple(x.stride()), tuple(x.size()))
        x = x.contiguous()

        d = self.dim
        nd = x.dim()
        if d >= 0:
            d = d % (nd + 1)
        else:
            d = nd + 1 + d

        M = int(x.numel()) // int(x.size(d))

        out = torch.empty((M,), dtype=torch.int8, device=x.device)

        if M == 0:
            return x.view(x.size()[:d] + x.size()[d + 1:])

        if int(x.size(d)) == 1:
            _fill_kernel[(triton.cdiv(M, 64),)](out, M, 64)
            return out.view(x.size()[:d] + x.size()[d + 1:])

        J = int(x.numel()) // M
        if J <= 64:
            BS = max(16, triton.next_power_of_2(J))
        else:
            BS = 1024

        dtype = x.dtype
        if _is_signed(dtype):
            max_i = _get_max_int(dtype)
            min_i = _get_min_int(dtype)
            fp_min = _get_fp_min(dtype)
        else:
            max_i = -1
            min_i = 0
            fp_min = 0.0

        _unsq_all_kernel[(M,)](
            x, out, M, J, max_i, min_i, fp_min, BS,
            num_warps=4 if BS <= 256 else 8,
        )
        return out.view(x.size()[:d] + x.size()[d + 1:])
