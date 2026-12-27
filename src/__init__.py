import warnings

# Spurious flags from NumPy 2.0 with Apple Accelerate; predictions are checked for finiteness.
warnings.filterwarnings("ignore", message=".*encountered in matmul")
