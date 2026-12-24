import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu_topk_lastdim_kernel(
    X, OUT, K, COLS, HAS_MORE, BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0)
    c0 = tl.arange(0, BLOCK_COL)
    cm = c0 < COLS
    x = tl.load(X + row * COLS + c0, mask=cm, other=0.0).to(tl.float32)

    if HAS_MORE:
        for _ in tl.range(0, K):
            b = tl.max(x)
            am = tl.argmax(x, 0)
            y = tl.where(b > 0.0, b, tl.exp(b) - 1.0)
            tl.store(OUT + row * K + c0, tl.where(c0 == am, y, 0.0), mask=cm)
            x = tl.where(c0 == am, float("-inf"), x)
    else:
        y = tl.where(x > 0.0, x, tl.exp(x) - 1.0)
        tl.store(OUT + row * K + c0, y, mask=cm)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        ndim = x.dim()
        if ndim == 1:
            N = int(x.shape[0]); M = 1
            xf = x.contiguous().view(1, N)
        else:
            xf = x.contiguous()
            M = int(xf.numel() // xf.shape[-1]); N = int(xf.shape[-1])
        K = min(k, N)
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_COL = max(triton.next_power_of_2(N), 1)
        if BLOCK_COL > 16384:
            BLOCK_COL = 16384
        _elu_topk_lastdim_kernel[(M,)](xf, out, K, N, bool(k < N), BLOCK_COL=BLOCK_COL)
        if ndim == 1:
            return out[0]
        if ndim == 2:
            return out
        return out.view(x.shape[:-1] + (K,))


if __name__ == "__main__":
    torch.manual_seed(0)
    import torch.nn.functional as F
    for dt in (torch.float32, torch.bfloat16):
        for shp, kk in [(64, 128), (64, 16), (3, 4, 8), (16,)]:
            x = torch.randn(*shp).to(dt)
            kv, _ = torch.topk(x.reshape(-1, shp[-1]), kk)
            ref = F.elu(kv).to(dt)
            got = ModelNew(kk)(x)
            r = ref.to(torch.float64).reshape(-1); g = got.to(torch.float64).reshape(-1)
            print(dt, shp, "k", kk, "shp_ok", tuple(got.shape) == tuple(ref.shape),
                  "abs", f"{(r - g).abs().max().item():.3g}",
                  "rel", f"{((r - g).abs() / (r.abs() + 1e-9)).max().item():.3g}")
