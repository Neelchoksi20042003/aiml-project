# ML Foundations Review — Capstone Viva Preparation

## NumPy axes
For a 2-D array, `axis=0` operates down rows and produces one result per column; `axis=1` operates across columns and produces one result per row. For example, `X.mean(axis=0)` computes each feature's mean across samples, while `X.mean(axis=1)` computes each sample's mean across features.

## Boolean masking
A Boolean mask selects elements where a condition is true: `X[X > 0]`. For row filtering, use a row-aligned mask such as `X[X[:, 0] > 0]`. The mask length must match the dimension being indexed. Combine multiple conditions with `&` or `|` and parenthesize each condition.

## Python lists versus NumPy arrays
A list is a general-purpose container and `+` concatenates lists. NumPy arrays are designed for numerical operations: `np.array([1, 2]) + np.array([3, 4])` performs element-wise addition. Arrays also support multidimensional shapes, broadcasting, vectorized operations and efficient numerical storage.

## Why NumPy can be faster
Many NumPy operations execute optimized compiled loops (often in C/Fortran or optimized numerical libraries) over homogeneous, contiguous data, reducing Python interpreter overhead and improving memory access. It is not that every NumPy expression is automatically faster; small operations, copies, or poorly vectorized code can reduce the benefit.

## Model-evaluation concepts
- **Average Precision:** summarizes precision-recall ranking performance across thresholds; useful when the positive class is relatively uncommon.
- **Stratification:** preserves approximate class proportions across folds/splits.
- **Pipeline:** keeps preprocessing fitted within each training fold, reducing leakage.
- **Paired fold comparison:** compares tuned and untuned scores on the same folds; the per-fold differences control for fold difficulty.
- **Test-set integrity:** a holdout inspected during model selection is no longer a pristine final estimate, even if the selection process is later corrected.
