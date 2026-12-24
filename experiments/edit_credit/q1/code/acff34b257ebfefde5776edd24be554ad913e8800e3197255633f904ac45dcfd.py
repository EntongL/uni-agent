import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    # x is (batch, M, N); each program handles one batch slice via 3D indexing
    # Actually x is 3D (batch, M, N). Handle batch in a separate dim.
    # We launch grid over (M/BM, N/BN, batch)
    batch = tl.program_id(2)
    idx = x_ptr + batch * M * N
    vals = tl.load(idx + offs_m[:, None] * N + offs_n[None, :],
                   mask=mask, other=0.0)
    # tril: keep where row >= col (diagonal=0)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    result = tl.where(tril_mask & mask, vals, 0.0)
    result = tl.sign(result)
    tl.store(out_ptr + batch * M * N + offs_m[:, None] * N + offs_n[None, :],
             result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, M, N = x.shape
        BM = 16
        BN = 16
        grid = (M // BM, N // BN, batch)
        _tril_sign_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
