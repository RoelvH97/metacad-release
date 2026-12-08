# import necessary libraries
import jax

# matrix products at full float32 precision, as in the test mode of main.py: the reduced-precision default of recent
# GPUs is coarser than the tolerances of the tests
jax.config.update("jax_default_matmul_precision", "float32")
