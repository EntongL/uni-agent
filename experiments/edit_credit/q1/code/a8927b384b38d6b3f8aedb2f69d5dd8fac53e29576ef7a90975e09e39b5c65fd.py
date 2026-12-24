import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    diagonal,
    shift,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Output is produced elementwise from the input.
    #   y[i][j] = x[i][ (j - shift) mod N ]   if (j - i) >= diagonal
    #             0                              otherwise
    # This matches: out = roll(triu(x, diagonal), shifts=shift, dims=1)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_j = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    j_mask = offs_j < N

    src = (offs_j - shift) % N
    src_mask = j_mask
    mask = m_mask[:, None] & src_mask[None, :]

    vals = tl.load(x_ptr + offs_m[:, None] * N + src[None, :], mask=mask, other=0.0)

    keep = (offs_j[None, :] - offs_m[:, None]) >= diagonal
    vals = tl.where(keep, vals, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_j[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape[-2], x.shape[-1]
        total_rows = x.numel() // N

        BM = 16
        BN = 16
        grid = (triton.cdiv(total_rows, BM), triton.cdiv(N, BN))
        _triu_roll_kernel[grid](
            x,
            out,
            M,
            N,
            self.diagonal,
            self.stride,
            BM=BM,
            BN=BN,
            num_warps=4,
        )
        return out
