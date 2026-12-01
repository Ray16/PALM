"""Dense/CSR factor operations without materializing a pairwise kernel.

Sparse factors stay sparse. Only fold sums (rank by number of folds), row/fold
scores and individual similarity columns become dense. This is essential for
exact categorical identity factors with many distinct repeated values.
"""

from __future__ import annotations
import numpy as np
from scipy import sparse


def validate_fold_weights(weights, k):
    W = (
        np.ones((k, k)) - np.eye(k)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if (
        W.shape != (k, k)
        or not np.isfinite(W).all()
        or (W < 0).any()
        or not np.allclose(W, W.T, rtol=0, atol=1e-12)
        or np.any(np.diag(W) != 0)
        or not np.any(W > 0)
    ):
        raise ValueError(
            "fold_weights must be a finite, non-negative, symmetric k-by-k matrix with zero diagonal and a positive pair"
        )
    return 0.5 * (W + W.T)


class FactorOps:
    def __init__(self, B, device: str | None = None):
        import torch

        self.torch = torch
        self.sparse = sparse.issparse(B)
        if self.sparse:
            self.B = sparse.csr_matrix(B, dtype=np.float32)
            self.B.sum_duplicates()
            self.B.sort_indices()
            finite = np.isfinite(self.B.data).all()
            self.device = "cpu"
        else:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.B = torch.as_tensor(B, dtype=torch.float32, device=self.device)
            finite = bool(torch.isfinite(self.B).all())
        self.shape = self.B.shape
        if len(self.shape) != 2 or self.shape[0] < 1 or not finite:
            raise ValueError("factor must be a nonempty finite dense or CSR matrix")

    def labels(self, labels, k):
        lab = (
            labels.detach().cpu().numpy()
            if hasattr(labels, "detach")
            else np.asarray(labels)
        )
        if (
            lab.shape != (self.shape[0],)
            or not np.issubdtype(lab.dtype, np.integer)
            or np.any((lab < 0) | (lab >= k))
        ):
            raise ValueError(
                "factor labels must be one valid integer fold index per row"
            )
        return self.torch.as_tensor(
            lab, dtype=self.torch.long, device=self.device
        ).clone()

    def sums(self, labels, k, precise=False):
        torch = self.torch
        if self.sparse:
            lab = labels.cpu().numpy()
            dtype = np.float64 if precise else np.float32
            counts = np.bincount(lab, minlength=k)
            indptr = np.zeros(k + 1, dtype=np.int64)
            indptr[1:] = np.cumsum(counts)
            indices = np.argsort(lab, kind="stable").astype(np.int32)
            data = np.ones(len(lab), dtype=dtype)
            Y_T = sparse.csr_matrix((data, indices, indptr), shape=(k, self.shape[0]))
            mat = self.B.astype(np.float64) if precise else self.B
            result = np.asarray((Y_T @ mat).toarray(), dtype=dtype)
            return torch.as_tensor(result, device=self.device)
        dtype = torch.float64 if precise else self.B.dtype
        P = torch.zeros(k, self.shape[1], dtype=dtype, device=self.device)
        if precise:
            for start in range(0, self.shape[0], 4096):
                P.index_add_(
                    0,
                    labels[start : start + 4096],
                    self.B[start : start + 4096].double(),
                )
        else:
            P.index_add_(0, labels, self.B)
        return P

    def mass(self, labels, k):
        use_precise = not self.sparse and self.shape[0] > 65536
        P = self.sums(labels, k, precise=use_precise)
        if use_precise:
            P = P.to(self.B.dtype)
        if self.sparse:
            return self.torch.as_tensor(
                np.asarray(self.B @ P.numpy().T), dtype=self.torch.float32
            )
        return self.B @ P.T

    def batched_sums(self, labels_list, k, precise=False):
        """Compute ``(k, r)`` fold sums for multiple label tensors simultaneously."""
        torch = self.torch
        R = len(labels_list)
        if R == 1:
            return [self.sums(labels_list[0], k, precise=precise)]
        if self.sparse or self.shape[0] <= 2048:
            return [self.sums(lab, k, precise=precise) for lab in labels_list]
        # Fused chunked one-hot SGEMM accumulated into float64 (or float32)
        n, r = self.shape
        offsets = (torch.arange(R, device=self.device)[:, None] * k)
        lab_stack = torch.stack(labels_list, dim=0) + offsets
        P_all = torch.zeros(R * k, r, dtype=torch.float64, device=self.device)
        block = 4096
        oh = torch.zeros(R * k, min(n, block), dtype=self.B.dtype, device=self.device)
        for s in range(0, n, block):
            e = min(n, s + block)
            oh_s = oh[:, : e - s]
            oh_s.zero_()
            oh_s.scatter_(0, lab_stack[:, s:e], 1.0)
            if precise:
                P_all += oh_s.double() @ self.B[s:e].double()
            else:
                P_all += (oh_s @ self.B[s:e]).double()
        if not precise:
            P_all = P_all.to(self.B.dtype)
        return list(P_all.split(k, dim=0))

    def mass_from_sums(self, P_list, k):
        """Compute point-to-fold similarity masses from precomputed ``(k, r)`` fold sums."""
        if not self.sparse:
            P_all = self.torch.cat([P.to(self.B.dtype) for P in P_list], dim=0)
            M_all = self.B @ P_all.T
            return list(M_all.split(k, dim=1))
        P_all = self.torch.cat([P.float() for P in P_list], dim=0)
        M_all = self.torch.as_tensor(
            np.asarray(self.B @ P_all.cpu().numpy().T), dtype=self.torch.float32
        )
        return list(M_all.split(k, dim=1))

    def batched_mass(self, labels_list, k):
        """Fused point-to-fold similarity masses for multiple label vectors.

        Streams ``self.B`` from memory once by stacking the ``(k, r)`` fold sums
        of all active restarts into a single ``(R*k, r)`` matrix before the GEMM.
        """
        use_precise = not self.sparse and self.shape[0] > 65536
        P_list = self.batched_sums(labels_list, k, precise=use_precise)
        return self.mass_from_sums(P_list, k)

    def diagonal(self):
        if self.sparse:
            return self.torch.as_tensor(
                np.asarray(self.B.multiply(self.B).sum(1)).ravel()
            )
        return self.torch.einsum("ij,ij->i", self.B, self.B)

    def column(self, v):
        if self.sparse:
            return self.torch.as_tensor((self.B @ self.B[v].T).toarray().ravel())
        return self.B @ self.B[v]

    def block(self, rows, columns, block_size=4096):
        """Selected kernel block; gather factor rows in bounded tiles.

        The output has len(rows) * len(columns) entries. The swap search
        supplies at most eight columns, independent of the dataset size.
        """
        torch = self.torch
        if self.sparse:
            ri = rows.detach().cpu().numpy()
            ci = columns.detach().cpu().numpy()
            return torch.as_tensor((self.B[ri] @ self.B[ci].T).toarray())
        out = torch.empty(len(rows), len(columns), dtype=self.B.dtype, device=self.device)
        right = self.B[columns].T
        for start in range(0, len(rows), block_size):
            out[start:start + block_size] = self.B[rows[start:start + block_size]] @ right
        return out

    def cost(self, labels, k, weights=None):
        W = validate_fold_weights(weights, k)
        P = self.sums(self.labels(labels, k), k, precise=True)
        gram = (P @ P.T).cpu().numpy()
        return 0.5 * float(np.sum(W * gram))


def factor_ops(B):
    return B if isinstance(B, FactorOps) else FactorOps(B)


def offdiagonal_mass(B):
    if sparse.issparse(B):
        total = np.asarray(B.sum(0, dtype=np.float64)).ravel()
        diagonal = float(B.astype(np.float64).multiply(B).sum())
    else:
        B = np.asarray(B)
        total = B.sum(0, dtype=np.float64)
        diagonal = sum(
            float(np.square(B[s : s + 4096].astype(np.float64)).sum())
            for s in range(0, len(B), 4096)
        )
    return 0.5 * (float(total @ total) - diagonal)
