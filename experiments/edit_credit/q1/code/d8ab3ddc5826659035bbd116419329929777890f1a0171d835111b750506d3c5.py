import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_rows_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    """Row-wise softmax over the last (N) dim of an (M,N) matrix, one program/row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    p = e / denom
    tl.store(Y + row * N + offs, p, mask=mask)


@triton.jit
def _mm_kernel(A, B, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mm = offs_m < M
    mn = offs_n < N
    mk = offs_k < K
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mm[:, None] & mk[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mn[None, :] & mk[:, None], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mm[:, None] & mn[None, :])


def _gemm(A, B, M, N, K, BM=128, BN=128, BK=64):
    C = torch.empty((M, N), dtype=A.dtype, device=A.device)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mm_kernel[grid](A, B, C, M, N, K, BM=BM, BN=BN, BK=BK)
    return C


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        w = self.weight
        M, K = input_tensor.shape
        N = w.shape[0]
        dev = input_tensor.device
        A = input_tensor

        if not getattr(self, "_diagnosed", False):
            self._diagnosed = True
            self._diag = []
            try:
                AWt = _gemm(A, w, M, N, K)
                s = AWt.softmax(dim=1)
                self._diag.append(
                    "HYP=softmax(mm(A,Wt)) row0: %s"
                    % ["%.5f" % x for x in s[0, 0:6].tolist()])
                self._diag.append(
                    "HYP row0 sum=%.5f max=%.5f mean=%.5f"
                    % (s[0].sum().item(), s[0].max().item(), s[0].mean().item()))
                self._diag.append(
                    "mm(A,Wt) row0: %s"
                    % ["%.5f" % x for x in AWt[0, 0:6].tolist()])
                self._diag.append(
                    "mm(A,Wt) row0 sum=%.4f max=%.4f mean=%.4f std=%.4f"
                    % (AWt[0].sum().item(), AWt[0].max().item(),
                       AWt[0].mean().item(), AWt[0].std().item()))
                self._diag.append(
                    "W row0: %s" % ["%.5f" % x for x in w[0, 0:6].tolist()])
                self._diag.append(
                    "W row127: %s" % ["%.5f" % x for x in w[127, 0:6].tolist()])
                self._diag.append(
                    "W[0] sum=%.4f max=%.4f min=%.4f"
                    % (w[0].sum().item(), w[0].max().item(), w[0].min().item()))
                self._diag.append(
                    "A[0,0:4]=%s" % ["%.5f" % x for x in A[0, 0:4].tolist()])
            except Exception as e:  # noqa: BLE001
                self._diag.append("ERR %s %s" % (type(e).__name__, e))

        # Candidate-3 hypothesis: returned tensor = softmax over output dim of A@W^T.
        mm = _gemm(A, w, M, N, K)
        out = torch.empty((M, N), dtype=mm.dtype, device=dev)
        _softmax_rows_kernel[(M,)](mm, out, M, N, BLOCK_N=triton.next_power_of_2(N))
        return out
