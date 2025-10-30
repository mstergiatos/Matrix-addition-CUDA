import numpy as np
from numba import cuda
from timeit import default_timer as timer

# Define the size of the arrays
N = 1000  

# CUDA kernel
@cuda.jit
def add_vectors(A, B, C):
    # C = A + B
    i = cuda.threadIdx.x 
    if i < C.shape[0]:
        C[i] = A[i] + B[i]

# Host code
A = np.random.random(N)
B = np.random.random(N)
C = np.zeros(N)

# Copy the arrays to the device
A_global_mem = cuda.to_device(A)
B_global_mem = cuda.to_device(B)

# Allocate memory on the device for the result
C_global_mem = cuda.device_array(N)

# Configure the blocks
threadsperblock = 1024
blockspergrid = (A.shape[0] + threadsperblock + 1) 

# Start the kernel
start_time = timer()
add_vectors[blockspergrid, threadsperblock](A_global_mem, B_global_mem, C_global_mem)
end_time = timer()

# Copy the result back to the host
C = C_global_mem.copy_to_host()

# Print time
print(f"Time taken: {end_time - start_time} seconds")


