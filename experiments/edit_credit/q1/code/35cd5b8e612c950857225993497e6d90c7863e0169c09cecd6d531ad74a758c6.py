import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ls_topk_kernel(
    x_ptr, out_ptr,
    M, N, H, W, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)
    r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mrow = r[:, None]

    col = tl.arange(0, BLOCK_N)
    ncol = col[None, :]
    moff = mrow * (N * H * W)
    xh = moff + ncol * (H * W) + pid_h * W + pid_w
    x = tl.load(x_ptr + xh)

    s0 = tl.max(x, 1)
    e = tl.exp(x - s0[:, None])
    ls = tl.sum(e, 1) + s0
    logit = x - (ls[:, None] + tl.log(ls[:, None]))
    nmask = (col < N)[None, :]

    topk_val = tl.full((BLOCK_M, K), float('-inf'), dtype=x.dtype)
    for kk in tl.static_range(K):
        kmask = (kk < N)
        cand = tl.max(tl.where(nmask, logit, float('-inf')), 1)
        cand = tl.where(kmask, cand, float('-inf'))
        topk_val = tl.where(kmask, cand, topk_val)
        kill = (nmask) & (logit >= cand[:, None])
        logit = tl.where(kill, float('-inf'), logit)

    kk_idx = tl.arange(0, K)
    val2 = tl.gather(topk_val, kk_idx[None, :], 1)
    val2 = tl.where(kk_idx[None, :] < K, val2, 0.0)
    out_h = moff + (K - 1 - kk_idx[None, :]) * (H * W) + pid_h * W + pid_w
    tl.store(out_ptr + out_h, val2)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = int(k)

    def forward(self, x):
        orig_shape = x.shape
        rank = x.dim()
        x2 = x.reshape(x.shape[0], -1)
        M = x2.shape[0]
        NW = x2.shape[1]
        K = self.k
        N0 = 1
        while N0 < NW:
            N0 = N0 << 1
        HW = NW // N0
        K0 = 1
        while K0 < K:
            K0 = K0 << 1
        M0 = 1
        while M0 < M:
            M0 = M0 << 1
        BM = M0
        out = torch.empty_like(x2)
        grid = (triton.cdiv(M, BM), HW, 1)
        _ls_topk_kernel[grid](
            x2, out,
            M, N0, HW, 1, K,
            BLOCK_M=BM, BLOCK_N=N0,
        )
        return out.reshape(orig_shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    from reference import Model as Ref, get_inputs, get_init_inputs

    kk = get_init_inputs()[0]
    ref = Ref(*get_init_inputs())
    cand = ModelNew(*get_init_inputs())
    xs = get_inputs()
    with torch.no_grad():
        rx = ref(*xs)
        cx = cand(*xs)
    diff = (rx - cx).abs().max().item()
    print("maxdiff", diff)
    print(rx[0, :, 0, 0])
    print(cx[0, :, 0, 0])
