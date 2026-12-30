"""TED Talks recommendation system. One module per box of the project workflow."""

import os

# ALS solves thousands of tiny equations. Several maths threads per equation get in each
# other's way and make training about 30 times slower, so we allow one. NumPy reads this
# only while it loads, which is why the scripts import tedrec before NumPy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
