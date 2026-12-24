import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_2d_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]
    offs = rm[:, None] * N + rn[None, :]
    x = tl.load(X + offs, mask=mask, other=0.0)
    posinf = float("inf")
    neginf = float("-inf")
    result = (x == posinf) | (x == neginf)
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_squeezed = torch.squeeze(x)
        shape = x_squeezed.shape
        out = torch.empty(shape, dtype=torch.bool, device=x.device)
        if out.numel() == 0:
            return out
        xc = x_squeezed.contiguous()
        if xc.dim() == 2:
            M, N = shape[0], shape[1]
            BM = min(triton.next_power_of_2(M), 128)
            BN = min(triton.next_power_of_2(N), 128)
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _isinf_2d_kernel[grid](xc, out, M, N, BM=BM, BN=BN)
        else:
            # Generic: flatten input and output, run as (1, total)
            flat_in = xc.view(-1)
            total = flat_in.numel()
            out_flat = out.view(-1)
            M2 = 1
            N2 = total
            BM2 = 1
            BN2 = min(triton.next_power_of_2(total), 1024)
            grid = (1, triton.cdiv(total, BN2))
            _isinf_2d_kernel[grid](flat_in, out_flat, M2, N2, BM=BM2, BN=BN2)
        return out
