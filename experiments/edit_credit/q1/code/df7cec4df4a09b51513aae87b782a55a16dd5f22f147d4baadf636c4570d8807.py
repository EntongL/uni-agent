import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_kernel(
    X, OUT,
    M, N,
    SOFTMAX_DIM: tl.constexpr,   # axis of F.softmax (0 -> reduce over M, 1 -> reduce over N)
    CNT_DIM: tl.constexpr,       # axis of count_nonzero; final result reduces this axis
    M_TILE: tl.constexpr,
    N_TILE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * M_TILE + tl.arange(0, M_TILE)
    offs_n = pid_n * N_TILE + tl.arange(0, N_TILE)
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs)

    if SOFTMAX_DIM == 0:
        # reduce over the M axis: x [M_TILE, N_TILE] -> [N_TILE]
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        denom = tl.sum(e, axis=0)
        sm = e / denom
        nz = tl.sum((sm > 0).to(tl.int32), axis=0).to(tl.int64)  # [N_TILE]
        cnt = nz  # count_nonzero dim=1 keeps dim1 -> per-column
        if CNT_DIM == 1:
            # reduce over N (this program's columns)
            total = tl.sum(cnt).to(tl.int64)
            tl.store(OUT + pid_n * N_TILE + tl.arange(0, N_TILE), total)
        else:
            # keep per-column -> one value per column n
            tl.store(OUT + pid_n * N_TILE + tl.arange(0, N_TILE), cnt)
    else:
        # reduce over the N axis: x [M_TILE, N_TILE] -> [M_TILE]
        m = tl.max(x, axis=1)
        e = tl.exp(x - m[:, None])
        denom = tl.sum(e, axis=1)
        sm = e / denom[:, None]
        nz = tl.sum((sm > 0).to(tl.int32), axis=1).to(tl.int64)  # [M_TILE]
        cnt = nz  # count_nonzero dim=0 keeps dim0 -> per-row
        if CNT_DIM == 0:
            # reduce over M (this program's rows)
            total = tl.sum(cnt).to(tl.int64)
            tl.store(OUT + pid_m * M_TILE + tl.arange(0, M_TILE), total)
        else:
            # keep per-row -> one value per row m
            tl.store(OUT + pid_m * M_TILE + tl.arange(0, M_TILE), cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        SOFTMAX_DIM = self.input_size
        CNT_DIM = self.output_size
        # result reduces CNT_DIM axis: len = N if CNT_DIM==1 else M
        res_len = N if CNT_DIM == 1 else M

        if SOFTMAX_DIM == 0:
            M_TILE = 32
            N_TILE = min(64, N)
            out = torch.empty(res_len, device=x.device, dtype=torch.int64)
            grid = (M // M_TILE, N // N_TILE)
            _softmax_count_kernel[grid](x, out, M, N, SOFTMAX_DIM=0, CNT_DIM=CNT_DIM,
                                        M_TILE=M_TILE, N_TILE=N_TILE)
            if CNT_DIM == 1:
                # out holds per-column partial sums over row-tiles; combine
                return out.view(M // M_TILE, N).sum(dim=0)
            return out
        else:
            M_TILE = min(32, M)
            N_TILE = 64
            out = torch.empty(res_len, device=x.device, dtype=torch.int64)
            grid = (M // M_TILE, N // N_TILE)
            _softmax_count_kernel[grid](x, out, M, N, SOFTMAX_DIM=1, CNT_DIM=CNT_DIM,
                                        M_TILE=M_TILE, N_TILE=N_TILE)
            if CNT_DIM == 0:
                # out holds per-row partial sums over col-tiles; combine
                return out.view(M, N // N_TILE).sum(dim=1)
            return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
