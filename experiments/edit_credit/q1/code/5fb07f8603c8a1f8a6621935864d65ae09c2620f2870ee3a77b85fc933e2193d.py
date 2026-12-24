import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out,
                        M,
                        BLOCK_M: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M

    acc = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    cnt = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for k0 in tl.range(0, M, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * M + cols[None, :],
                    mask=row_mask[:, None] & (cols[None, :] < M),
                    other=float("-inf"))
        s = tl.sum(x, axis=1)
        # s counts values <= acc, i.e. the number of elements with rank > acc.
        # For the lower-middle rank r0 = M//2 (1-indexed), we need exactly
        # (M//2) values strictly below the candidate.
        cnt = tl.where(s > (M // 2), 1, 0) + cnt
        acc = tl.where(s > (M // 2), x, acc)

    # acc now holds the lower-middle value.
    lower = acc
    # upper = smallest value with rank > (M//2), i.e. first element greater
    # than the lower-middle value.
    up_acc = tl.full((BLOCK_M,), float("inf"), dtype=tl.float32)
    for k0 in tl.range(0, M, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * M + cols[None, :],
                    mask=row_mask[:, None] & (cols[None, :] < M),
                    other=float("inf"))
        gt = x > lower
        # take min over columns where gt is true
        up_acc = tl.min(tl.where(gt, x, float("inf")), axis=1)
    upper = up_acc

    med = (lower + upper) * 0.5
    y = tl.math.tanh(med)
    tl.store(Out + rows, y, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_M = 8
        BLOCK_K = triton.next_power_of_2(max(M, 1))
        grid = (triton.cdiv(N, BLOCK_M),)
        _median_tanh_kernel[grid](x, out, M,
                                  BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
