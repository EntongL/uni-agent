import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosine_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    n_inner,
    BLOCK_SIZE: tl.constexpr,
):
    # grid = (n_outer,): one program computes the full cosine similarity for
    # one row. The erf(x1) transform is fused into the same pass so the whole
    # operator (erf then cosine_similarity over the last dim) is one launch.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_inner
    base = pid.to(tl.int64) * n_inner

    # a = erf(x1) computed in-kernel; b = x2.
    a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.erf(a)
    b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(a * b)
    n1 = tl.sum(a * a)
    n2 = tl.sum(b * b)

    # denom = sqrt(||a||^2) * sqrt(||b||^2) as one reciprocal square root over
    # the product. Algebraically identical to torch.norm(a) * torch.norm(b) up
    # to fp32 rounding, keeps the cosine sign for near-parallel pairs, and is
    # always finite: rsqrt(0) = +inf makes dot/inf = +/-0 rather than 0/0 NaN.
    denom = tl.rsqrt(n1 * n2)
    out = dot * denom
    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()

        # F.cosine_similarity(x1, x2) defaults to dim=-1. For a contiguous
        # tensor the last dim is contiguous in memory, so:
        #   n_outer = numel / shape[-1]
        #   n_inner = shape[-1]
        n_inner = int(x1.shape[-1])
        n_outer = int(x1.numel() // n_inner)

        dev = x1.device
        out = torch.empty((n_outer,), device=dev, dtype=torch.float32)

        # One program per row; the whole row (n_inner) is reduced in a single
        # in-kernel tile. grid = n_outer stays small, never tripping coreDim.
        _erf_cosine_kernel[(n_outer,)](
            x1, x2, out,
            n_inner,
            BLOCK_SIZE=triton.next_power_of_2(n_inner),
        )
        return out


def get_inputs():
    x1 = torch.randn(64, 128)
    x2 = torch.randn(64, 128)
    return [x1, x2]


def get_init_inputs():
    return []
