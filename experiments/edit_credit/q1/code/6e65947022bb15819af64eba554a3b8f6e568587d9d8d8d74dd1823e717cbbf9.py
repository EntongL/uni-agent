import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M,
    K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    x_base = x_ptr + (b * (M * K)).to(tl.int32)
    y_base = y_ptr + (b * (K * N)).to(tl.int32)

    for _ in range(0, K, BK):
        a = tl.load(x_base + rm[:, None] * K + rk[None, :])
        c = tl.load(y_base + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, c)

    tile_sum = tl.sum(acc)
    tl.atomic_add(out_ptr, tile_sum)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._dbg = 0

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.zeros((), device=x.device, dtype=torch.float32)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, out, B, M, K=K, N=N, BM=BM, BN=BN, BK=BK)

        if self._dbg < 2:
            self._dbg += 1
            xf = x.float()
            yf = y.float()
            bf = torch.bmm(xf, yf)
            torch_bf32 = torch.sum(bf)
            torch_bf64 = torch.sum(bf.double())
            # manual elementwise fp32 bmm-sum
            s32 = torch.zeros((), dtype=torch.float32)
            for bb in range(B):
                s32 = s32 + torch.sum(torch.matmul(xf[bb], yf[bb]))
            # fp64 manual
            xd = x.double()
            yd = y.double()
            s64 = torch.zeros((), dtype=torch.float64)
            for bb in range(B):
                s64 = s64 + torch.sum(torch.matmul(xd[bb], yd[bb]))
            print("DIAG shape x", tuple(x.shape), "y", tuple(y.shape),
                  "xdt", x.dtype, "ydt", y.dtype,
                  "xval", x.flatten()[:3].tolist(),
                  "yval", y.flatten()[:3].tolist())
            print("DIAG triton_out=", out.item(),
                  "torch_bf32=", torch_bf32.item(),
                  "torch_bf64=", torch_bf64.item(),
                  "man32=", s32.item(), "man64=", s64.item(),
                  "bf32val=", bf.flatten()[:3].tolist(),
                  "bf64val=", bf.double().flatten()[:3].tolist(),
                  "flush")
        return out
