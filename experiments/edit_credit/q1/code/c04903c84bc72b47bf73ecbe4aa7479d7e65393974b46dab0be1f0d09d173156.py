import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, Other, Out,
                     B, C, H, W,
                     BM, BN,
                     num_warps=4):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < B
    mask_n = offs_n < H

    # x shape (B, C, H, W), contiguous. stride_b = C*H*W, stride_c = H*W, stride_h = W
    base = (offs_m[:, None] * (C * H * W)) + (offs_n[None, :] * W)
    acc = tl.full((BM, BN), 1.0, tl.float32)
    for c in tl.range(0, C):
        ptrs = X + base + (c * H * W)
        vals = tl.load(ptrs, mask=mask_m[:, None] & mask_n[None, :], other=1.0)
        acc = acc * vals

    # other shape (1, H, W), contiguous
    other = tl.load(Other + offs_n, mask=mask_n, other=0)
    other_b = tl.broadcast_to(other[None, :], (BM, BN))

    xi = acc.to(tl.int64)
    oi = other_b.to(tl.int64)
    xo = tl.bitwise_xor(xi, oi).to(tl.float32)

    # out shape (B, 1, H, W), contiguous. stride_b = H*W, stride_h = W
    optrs = Out + (offs_m[:, None] * (H * W)) + (offs_n[None, :] * W)
    tl.store(optrs, xo, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self._input_shape = input_shape
        self._other_shape = other_shape

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        BM = 64
        BN = 64
        grid = (triton.cdiv(B, BM), triton.cdiv(H, BN))
        _prod_xor_kernel[grid](x, self.other, out,
                               B, C, H, W,
                               BM, BN)
        return out


if __name__ == "__main__":
    batch_size = 128
    input_shape = (batch_size, 3, 64, 64)
    other_shape = (1, 64, 64)

    ref = Model(input_shape, other_shape)
    new = ModelNew(input_shape, other_shape)
    new.other = ref.other.detach().clone()

    x = torch.randn(input_shape)
    r = ref(x)
    n = new(x)
    print("shape ref", r.shape, "new", n.shape)
    print("max diff", (r - n).abs().max().item())
    print("match", torch.equal(r, n))
