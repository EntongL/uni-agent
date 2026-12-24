import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, M, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m2 = offs_m[:, None]
    c2 = tl.arange(0, BLOCK_C).reshape(1, BLOCK_C)

    idx = m2 * C + c2
    bidx = m2 * C + (C // 2) + c2
    oidx = m2 * (C // 2) + c2

    mmask = offs_m < M
    cmask = tl.arange(0, BLOCK_C) < C
    mask2 = mmask[:, None] & cmask[None, :]

    a = tl.load(x_ptr + idx, mask=mask2, other=0.0)
    b = tl.load(x_ptr + bidx, mask=mask2, other=0.0)

    res = a * tl.sigmoid(b)

    tl.store(out_ptr + oidx, res, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape

    def forward(self, x):
        x = x.contiguous()
        M, C = x.shape
        H = C // 2
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_C = max(1, min(128, triton.next_power_of_2(H)))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_C))
        _glu_kernel[grid](x, out, M, C, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C)
        return out


if __name__ == "__main__":
    from reference import Model, get_inputs, get_init_inputs

    init = get_init_inputs()
    ref = Model(*init).eval()
    cand = ModelNew(*init).eval()

    inp = get_inputs()
    with torch.no_grad():
        r = ref(*inp)
        c = cand(*inp)

    print("ref shape", tuple(r.shape), "cand shape", tuple(c.shape))
    print("max abs diff", (r - c).abs().max().item())
    print(torch.allclose(r, c, atol=1e-5, rtol=1e-5))
