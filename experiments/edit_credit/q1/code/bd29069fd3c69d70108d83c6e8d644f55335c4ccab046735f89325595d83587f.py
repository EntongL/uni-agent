import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_4d_kernel(X, Out,
                    C, H, W,
                    K: tl.constexpr,
                    BLOCK_W: tl.constexpr):
    # X: (B, C, H, W) contiguous, Out: (B, C, H, K)
    # Each program: one (b, c, h) triple, processes W elements to produce K top values
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    w_offs = tl.arange(0, BLOCK_W)
    w_mask = w_offs < W

    # Load X[b, c, h, 0:W]
    x_row_ptr = X + ((pid_b * C + pid_c) * H + pid_h) * W
    vals = tl.load(x_row_ptr + w_offs, mask=w_mask, other=float('-inf'))

    # Iterative top-K extraction
    killed = tl.zeros([BLOCK_W], dtype=tl.int1)
    o_row_ptr = Out + ((pid_b * C + pid_c) * H + pid_h) * K

    for ki in tl.static_range(K):
        active = tl.where(killed, float('-inf'), vals)
        cur_max = tl.max(active, axis=0)
        tl.store(o_row_ptr + ki, cur_max)
        is_argmax = (active == cur_max) & (~killed)
        killed = killed | is_argmax


@triton.jit
def _topk_2d_fallback(X, Out, M,
                      K: tl.constexpr, N: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mk = offs < N
    v = tl.load(X + row * N + offs, mask=mk, other=float('-inf'))
    kil = tl.zeros([BLOCK_N], dtype=tl.int1)
    for ki in tl.static_range(K):
        act = tl.where(kil, float('-inf'), v)
        cm = tl.max(act, axis=0)
        tl.store(Out + row * K + ki, cm)
        kil = kil | ((act == cm) & (~kil))


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        sq_dim = self.dim
        ndim = x.dim()

        # Check if squeeze would actually remove a dimension
        squeeze_active = (sq_dim < ndim) and (x.shape[sq_dim] == 1)

        if not squeeze_active:
            # Squeeze is a no-op. x is 4D: (B, C, H, W)
            B, C, H, W = x.shape
            x_c = x.contiguous()
            out = torch.empty((B, C, H, k), dtype=x.dtype, device=x.device)
            BLOCK_W = triton.next_power_of_2(W)
            grid = (B, C, H)
            _topk_4d_kernel[grid](
                x_c, out,
                C, H, W,
                K=k,
                BLOCK_W=BLOCK_W,
            )
            return out
        else:
            # Squeeze actually removes a dim - use generic 2D path
            x_sq = x.squeeze(dim=sq_dim)
            N = x_sq.shape[-1]
            M = x_sq.numel() // N
            x_2d = x_sq.contiguous().view(M, N)
            out_2d = torch.empty((M, k), dtype=x.dtype, device=x.device)
            BLOCK_N = triton.next_power_of_2(N)
            _topk_2d_fallback[(M,)](x_2d, out_2d, M, K=k, N=N, BLOCK_N=BLOCK_N)
            out_shape = list(x_sq.shape[:-1]) + [k]
            return out_2d.view(out_shape)
