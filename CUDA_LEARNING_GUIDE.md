# Learning CUDA with Tic Tac Toe AI

This project teaches you CUDA programming by building an AI that learns to play Tic Tac Toe. The GPU acceleration makes training dramatically faster.

## Project Architecture

```
Python Q-Learning (CPU)          CUDA Parallel Training (GPU)
├── Game Environment             ├── Parallel Game Simulation
├── Q-Learning Algorithm         ├── Parallel Q-Table Updates
└── Single-threaded Training     └── 1000s of games simultaneously
    (~100 games/sec)                 (~100,000+ games/sec)
```

## Part 1: Understanding the Python Foundation

### What is Q-Learning?

Q-Learning teaches an agent to make decisions by learning a "Q-value" for each (state, action) pair:
- **State**: Current board configuration
- **Action**: Which move to make
- **Q-value**: Expected future reward for taking that action

The agent learns through trial and error:
1. Try different moves
2. See what happens (win, lose, or continue)
3. Update beliefs about which moves are good
4. Gradually get better at playing

### Training Process

```python
for each game:
    while game not over:
        1. Look at board state
        2. Choose action (explore vs exploit)
        3. Make move
        4. Get reward
        5. Update Q-value: Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
```

## Part 2: Why GPU Acceleration?

### The Parallelization Opportunity

Training requires playing **millions** of games. Each game is independent, making this embarrassingly parallel:

```
CPU (Sequential):          GPU (Parallel):
Game 1                     Game 1 | Game 2 | Game 3 | ... | Game 1000
Game 2                     All running simultaneously!
Game 3
...
Game 1000
```

### Speed Comparison

- **CPU**: ~100-1,000 games/second (single thread)
- **GPU**: ~100,000-1,000,000+ games/second (thousands of threads)

**Result**: What takes 10 hours on CPU takes 1 minute on GPU!

## Part 3: CUDA Programming Fundamentals

### Key CUDA Concepts

#### 1. **Host vs Device**
- **Host**: Your CPU and its memory (RAM)
- **Device**: Your GPU and its memory (VRAM)

```c
// Host code (runs on CPU)
int main() {
    int* data = malloc(1000 * sizeof(int));  // CPU memory
    
    // Device code preparation
    int* d_data;
    cudaMalloc(&d_data, 1000 * sizeof(int)); // GPU memory
    cudaMemcpy(d_data, data, ...);           // Copy CPU → GPU
}
```

#### 2. **Kernels**
Functions that run on the GPU, marked with `__global__`:

```c
__global__ void simulate_game(GameState* games, int num_games) {
    // This code runs on GPU!
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_games) {
        // Each thread simulates one game
        play_game(&games[idx]);
    }
}
```

#### 3. **Thread Organization**

CUDA organizes thousands of threads into a hierarchy:

```
Grid (entire GPU)
└── Blocks (groups of threads)
    └── Threads (individual workers)

Example: 1 million games
└── 4,000 blocks
    └── 256 threads per block
```

**Thread Index Calculation**:
```c
int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
// blockIdx.x  = which block (0 to 3,999)
// blockDim.x  = threads per block (256)
// threadIdx.x = thread within block (0 to 255)
```

#### 4. **Memory Types**

```c
__global__     // Global memory: slow but large (GB)
__shared__     // Shared memory: fast but small (KB), shared within block
__device__     // Device memory: GPU-side variables
__host__       // Host memory: CPU-side variables
```

### CUDA Memory Management

```c
// 1. Allocate GPU memory
int* d_array;
cudaMalloc(&d_array, size);

// 2. Copy data to GPU
cudaMemcpy(d_array, h_array, size, cudaMemcpyHostToDevice);

// 3. Launch kernel
kernel<<<num_blocks, threads_per_block>>>(d_array);

// 4. Copy results back
cudaMemcpy(h_array, d_array, size, cudaMemcpyDeviceToHost);

// 5. Free GPU memory
cudaFree(d_array);
```

### Launching Kernels

```c
// Syntax: kernel<<<grid_size, block_size>>>(args)

// Example 1: Process 1024 elements
process<<<4, 256>>>(data, 1024);
// 4 blocks × 256 threads = 1024 threads total

// Example 2: Variable size
int n = 10000;
int block_size = 256;
int grid_size = (n + block_size - 1) / block_size;  // Ceiling division
process<<<grid_size, block_size>>>(data, n);
```

## Part 4: Tic Tac Toe CUDA Implementation

### Our CUDA Architecture

```c
__global__ void simulate_games_kernel(
    GameState* games,      // Array of game states (one per thread)
    int num_games,         // Total number of games to simulate
    curandState* rand_states,  // Random number generators
    int* wins_x,           // Shared counter (atomic updates)
    int* wins_o,
    int* ties
) {
    // 1. Get unique thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_games) return;
    
    // 2. Each thread simulates one complete game
    GameState* game = &games[idx];
    play_full_game(game, &rand_states[idx]);
    
    // 3. Update global statistics (atomically for thread safety)
    if (game->winner == 1) atomicAdd(wins_x, 1);
}
```

### Key Features

1. **Parallel Game Simulation**: Each thread plays an independent game
2. **Random Number Generation**: Each thread has its own RNG (`curandState`)
3. **Atomic Operations**: Thread-safe counter updates
4. **Board State Hashing**: Quick state identification for Q-table

### Device Functions

These run on GPU but are called by other GPU functions:

```c
__device__ char check_winner(char* board, char player) {
    // Check all winning combinations
    // Runs directly on GPU, no host/device transfer
}

__device__ int get_available_moves(char* board, char* moves) {
    // Find all empty squares
}

__device__ long long hash_board(char* board) {
    // Convert board to unique number
    // Base-3 representation: 0=empty, 1=X, 2=O
}
```

## Part 5: Setting Up CUDA Development

### Installation

#### Ubuntu/Linux
```bash
# Install CUDA Toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get install cuda-toolkit-12-3

# Add to PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

#### Windows
1. Download CUDA Toolkit from [NVIDIA website](https://developer.nvidia.com/cuda-downloads)
2. Install Visual Studio 2019+ (required for compiler)
3. Run CUDA installer

#### macOS
Note: NVIDIA GPUs are not supported on modern Macs. Use Linux or Windows.

### Verify Installation

```bash
nvcc --version          # Check CUDA compiler
nvidia-smi              # Check GPU status
```

### Compile the Code

```bash
# Basic compilation
nvcc cuda_tictactoe.cu -o cuda_tictactoe

# With optimization
nvcc -O3 -arch=sm_50 cuda_tictactoe.cu -o cuda_tictactoe

# Architecture flags:
# sm_75: RTX 2000 series
# sm_80: RTX 3000 series, A100
# sm_86: RTX 3050/3060
# sm_89: RTX 4000 series
```

### Run the Program

```bash
./cuda_tictactoe
```

## Part 6: Integration with Q-Learning

### Hybrid Approach (Best for Learning)

```python
# Python: Q-Learning logic and high-level control
# CUDA: Parallel game simulation for training data

import ctypes
import numpy as np

class CUDAAcceleratedTrainer:
    def __init__(self):
        # Load CUDA library
        self.cuda_lib = ctypes.CDLL('./cuda_tictactoe.so')
        
    def generate_training_data(self, num_games):
        """Use CUDA to simulate games in parallel."""
        # GPU generates millions of game states
        states, actions, rewards = self.cuda_lib.simulate_games(num_games)
        return states, actions, rewards
    
    def update_q_table(self, states, actions, rewards):
        """CPU updates Q-values (can also be parallelized)."""
        for state, action, reward in zip(states, actions, rewards):
            self.q_table[state, action] = update_formula(...)
```

### What to Parallelize

✅ **Good for GPU:**
- Game simulation (thousands in parallel)
- Batch Q-value updates
- Policy evaluation across all states
- Monte Carlo tree search

❌ **Keep on CPU:**
- Q-table storage (hash map)
- High-level training loop
- Model saving/loading
- Visualization

## Part 7: Learning Path

### Week 1: Python Foundation
1. ✅ Understand Q-Learning algorithm
2. ✅ Run `q_learning_tictactoe.py`
3. ✅ Experiment with hyperparameters (learning rate, epsilon)
4. ✅ Visualize training progress

### Week 2: CUDA Basics
1. ✅ Read CUDA documentation
2. ✅ Compile and run `cuda_tictactoe.cu`
3. ✅ Modify kernel to print thread IDs
4. ✅ Experiment with block/grid sizes

### Week 3: Advanced CUDA
1. Profile with `nvprof` or Nsight
2. Add shared memory optimization
3. Implement parallel Q-table updates
4. Benchmark: CPU vs GPU speedup

### Week 4: Full Integration
1. Connect CUDA simulation to Python Q-Learning
2. Train agent on millions of games
3. Compare performance: baseline vs CUDA-accelerated
4. Extend to other games (Connect Four, Chess)

## Part 8: Performance Optimization Tips

### 1. Memory Coalescing
```c
// Bad: Each thread accesses random memory
data[idx * 1000]

// Good: Adjacent threads access adjacent memory
data[idx]
```

### 2. Occupancy
```bash
# Check occupancy
nvcc --ptxas-options=-v cuda_tictactoe.cu

# Aim for:
# - Threads per block: 256 or 512
# - Registers per thread: < 32
# - Shared memory usage: < 50% of available
```

### 3. Atomic Operation Reduction
```c
// Instead of: atomicAdd(counter, 1) in every thread
// Use: Parallel reduction in shared memory, then one atomic add
```

## Part 9: Debugging CUDA Code

### Common Errors

```c
// Error 1: Out-of-bounds access
int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= num_elements) return;  // Always check!

// Error 2: Race condition
// Bad:
counter++;  // Multiple threads: data race!

// Good:
atomicAdd(&counter, 1);  // Thread-safe

// Error 3: Not synchronizing
cudaMemcpy(...);
process_data();  // Wrong! GPU might not be done

cudaDeviceSynchronize();  // Wait for GPU
process_data();  // Now it's safe
```

### Debugging Tools

```bash
# Check for CUDA errors
cuda-memcheck ./cuda_tictactoe

# Profile performance
nvprof ./cuda_tictactoe

# Visual profiler
nsys profile --stats=true ./cuda_tictactoe
```

## Part 10: Next Steps

### Extend the Project

1. **Neural Network Q-Learning (DQN)**
   - Replace Q-table with neural network
   - Use CUDA for forward/backward passes
   - Libraries: cuDNN, PyTorch, TensorFlow

2. **More Complex Games**
   - Connect Four (7×6 board)
   - Chess (challenging but possible)
   - Go (requires deep learning)

3. **Advanced RL Algorithms**
   - Actor-Critic methods
   - Proximal Policy Optimization (PPO)
   - AlphaZero-style Monte Carlo Tree Search

### Resources

- **CUDA Programming Guide**: [docs.nvidia.com/cuda](https://docs.nvidia.com/cuda/)
- **CUDA by Example**: Book by Sanders & Kandrot
- **Udacity Course**: Intro to Parallel Programming
- **NVIDIA Blog**: [developer.nvidia.com/blog](https://developer.nvidia.com/blog)

## Conclusion

This project gives you hands-on experience with:
- ✅ Reinforcement learning (Q-Learning)
- ✅ CUDA programming fundamentals
- ✅ GPU memory management
- ✅ Parallel algorithm design
- ✅ Performance optimization

Start with the Python code, understand the algorithm, then gradually add CUDA acceleration. By the end, you'll have a solid foundation in GPU computing!

---

**Questions? Common Issues:**

Q: "No CUDA-capable device found"
A: Check `nvidia-smi`. Make sure drivers are installed.

Q: "Kernel launch failed"
A: Check grid/block sizes don't exceed GPU limits.

Q: "My GPU isn't faster!"
A: Small problem sizes have overhead. Use millions of games.

Q: "How do I know my GPU architecture?"
A: Run `nvidia-smi` and look up your GPU model.
