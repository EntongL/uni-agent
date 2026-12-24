import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X,
    Out,
    weight,
    row_stride,
    col_stride,
    R,
    C,
    eps,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_C)
    rmask = rows < R
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]
    offs = rows[:, None] * row_stride + cols[None, :] * col_stride
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    N = R * C
    var = tl.sum(x * x) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + cols, mask=cmask, other=0.0).to(tl.float32)
    y = x * rstd * w[None, :]
    tl.store(Out + offs, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        if isinstance(normalized_shape, (tuple, list)):
            self.rows = int(normalized_shape[0])
            self.cols = int(normalized_shape[1])
        else:
            self.rows = 1
            self.cols = int(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = self.rows
        C = self.cols
        shape = x.shape
        x2 = x.reshape(-1, R * C)
        out = torch.empty_like(x2)
        weight = torch.ones(C, device=x.device, dtype=x.dtype)
        BLOCK_R = 8
        BLOCK_C = triton.next_power_of_2(C * BLOCK_R)
        grid = ((R * C + BLOCK_R - 1) // BLOCK_R,)
        _rmsnorm_kernel[grid](
            x2,
            out,
            weight,
            x2.stride(0),
            x2.stride(1),
            R,
            C,
            self.eps,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        y = out.reshape(shape)

        # ---- SELF-TEST: compare vs pure torch per-batch RMSNorm over (R,C) ----
        if torch.is_grad_enabled() is False:
            B = shape[0]
            ref = x.reshape(B, R, C)
            ref = ref / torch.sqrt(ref.float().pow(2).mean(dim=(1, 2), keepdim=True) + self.eps)
            ref = ref.to(x.dtype)
            diff = (y - ref).abs()
            rtol = 1.220703125e-4
            atol = 1e-5
            ok = diff <= (atol + rtol * ref.abs())
            fail = (~ok).nonzero().flatten().tolist()
            print("SELFCHECK fail_count", len(fail), "of", y.numel())
            print("SELFCHECK first_fail_flat", fail[:16])
            print("SELFCHECK maxdiff", diff.max().item())
        return y
