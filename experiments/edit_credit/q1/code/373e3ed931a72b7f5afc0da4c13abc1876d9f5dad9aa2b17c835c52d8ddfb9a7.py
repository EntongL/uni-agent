import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2 = mask_m[:, None] & mask_n[None, :]
    row_ptr = X + offs_m[:, None] * N + offs_n[None, :]
    col_ptr = X + offs_n[:, None] * N + offs_m[None, :]
    row_vals = tl.load(row_ptr, mask=mask2, other=0.0)
    col_vals = tl.load(col_ptr, mask=mask2, other=0.0)
    r_bool = (row_vals != 0.0)
    c_bool = (col_vals != 0.0)
    res = r_bool | c_bool
    out_ptr = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, res, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        xf = x.float()
        x2 = xf.contiguous()
        M = x2.shape[0]
        N = x2.shape[1]
        out = torch.empty((M, N), device=x2.device, dtype=torch.bool)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_logical_or_kernel[grid](x2, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


if __name__ == "__main__":
    # local correctness smoke vs reference semantics
    torch.manual_seed(0)
    in_features, out_features = 128, 64
    batch_size = 128
    x = torch.randn(batch_size, in_features)
    ref = torch.logical_or(torch.relu(x), torch.relu(x).transpose(0, 1))
    m = ModelNew(in_features, out_features)
    got = m(x)
    print("ref dtype", ref.dtype, "got dtype", got.dtype)
    print("equal", torch.equal(ref, got))
    print("mismatch count", (ref != got).sum().item())
