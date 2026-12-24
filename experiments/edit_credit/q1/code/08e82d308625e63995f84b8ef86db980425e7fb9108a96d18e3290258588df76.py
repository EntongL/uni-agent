import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    M,
    C,
    repeats,
    nan_val,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    in_m = rm // (repeats * repeats)

    mask = (rm < M) & (rc < C)
    offs_in = in_m[:, None] * C + rc[None, :]
    offs_out = rm[:, None] * C + rc[None, :]

    x = tl.load(x_ptr + offs_in, mask=mask, other=tl.zeros_like(mask, dtype=x_ptr.dtype.element_ty))
    x = tl.where(x != x, nan_val, x)
    tl.store(out_ptr + offs_out, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() == 1:
            M = x.shape[0]
            C = 1
            repeats = self.repeats
        else:
            M = x.shape[0]
            C = x.numel() // M
            repeats = self.repeats

        out = torch.empty((M * repeats, C), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        grid = (triton.cdiv(M * repeats, 32), triton.cdiv(C, BLOCK_C))
        _repeat_interleave_nan_to_num_kernel[grid](
            x,
            out,
            M * repeats,
            C,
            repeats,
            self.nan_to_num,
            BLOCK_M=32,
            BLOCK_C=BLOCK_C,
        )

        if x.dim() == 1:
            return out[:, 0]
        return out.view(x.shape[0] * repeats, *x.shape[1:])
