# CLAUDE.md - AI Assistant Guide for CUDA Tic-Tac-Toe Project

**Last Updated**: 2025-11-15
**Project**: CUDA-Accelerated Tic-Tac-Toe with Q-Learning
**Developer**: Reyburn Engineering
**License**: MIT

---

## Project Overview

This is a GPU-accelerated reinforcement learning project that trains AI agents to play Tic-Tac-Toe using Q-learning. The project demonstrates CUDA programming fundamentals by parallelizing game simulations on NVIDIA GPUs, achieving 1000x+ speedup over CPU implementations.

**Key Features**:
- CUDA-accelerated parallel game simulations (5M+ games/second)
- Real Q-learning implementation that improves over time
- Interactive gameplay against trained AI
- Python and C/CUDA implementations for comparison
- Educational focus on learning CUDA programming

**Performance Metrics**:
- CPU (Python): ~100 games/second
- GPU (CUDA): ~100,000+ games/second
- Speedup: ~1000x

---

## Repository Structure

```
tick-tack-toe-cuda/
├── CLAUDE.md                       # This file - AI assistant guide
├── README.md                       # User-facing quick start guide
├── PROJECT_README.md               # Project description and learning path
├── CUDA_LEARNING_GUIDE.md          # Comprehensive CUDA tutorial (11KB)
├── Makefile                        # Build automation system
│
├── Python Implementations:
│   ├── tic_tac_toe.py              # Basic interactive game (human vs human/AI)
│   ├── q_learning_tictactoe.py     # CPU-based Q-Learning trainer (~11KB)
│   └── python_cuda_integration.py  # Python↔CUDA bridge example (~9KB)
│
├── CUDA Implementations:
│   ├── cuda_tictactoe.cu           # Basic GPU-accelerated simulation (~8KB)
│   ├── cuda_tictactoe_interactive.cu # Interactive GPU version (~15KB)
│   └── cuda_qlearning_tictactoe.cu # Full Q-Learning on GPU (~21KB)
│
├── Build Artifacts (gitignored):
│   ├── cuda_tictactoe              # Compiled binary (1.5MB)
│   ├── tictactoe                   # Compiled binary (1.6MB)
│   └── libcuda_tictactoe.so        # Shared library (if built)
│
└── Training Data:
    ├── agent_x.pkl                 # Trained X agent (~720KB)
    ├── agent_o.pkl                 # Trained O agent (~722KB)
    └── q_table.dat                 # Q-table data (~480KB)
```

### File Categories

**Documentation** (READ FIRST):
- `README.md` - Quick start for end users
- `PROJECT_README.md` - Learning path and project goals
- `CUDA_LEARNING_GUIDE.md` - In-depth CUDA tutorial
- `CLAUDE.md` - This file (AI assistant guide)

**Python Source**:
- `tic_tac_toe.py` - Simple game environment
- `q_learning_tictactoe.py` - Reference CPU implementation
- `python_cuda_integration.py` - Example of Python-CUDA integration via ctypes

**CUDA Source**:
- `cuda_tictactoe.cu` - Basic parallel simulation
- `cuda_tictactoe_interactive.cu` - Human vs AI gameplay
- `cuda_qlearning_tictactoe.cu` - Full GPU-accelerated Q-learning

**Build System**:
- `Makefile` - Comprehensive build targets (see section below)

---

## Technology Stack

### Languages & Frameworks
- **CUDA C/C++**: GPU kernel programming (compute capability sm_50+)
- **Python 3**: High-level training logic and prototyping
- **NumPy**: Array operations and Q-table management
- **CuPy**: GPU-accelerated NumPy alternative (optional)

### CUDA Components
- **CUDA Toolkit**: Version 11.x or 12.x
- **cuRAND**: Random number generation on GPU
- **CUDA Runtime API**: Memory management and kernel launches

### Development Tools
- **nvcc**: NVIDIA CUDA Compiler
- **gcc/g++**: Host compiler (for CPU code)
- **make**: Build automation
- **nvidia-smi**: GPU monitoring
- **nvprof/nsys**: Performance profiling
- **cuda-memcheck**: Memory error detection

### Python Dependencies
```python
numpy           # Array operations
pickle          # Model serialization
collections     # defaultdict for Q-tables
random          # Epsilon-greedy exploration
ctypes          # C/CUDA library binding
```

---

## Development Workflows

### Initial Setup

1. **Verify GPU Availability**:
```bash
nvidia-smi                    # Check GPU status
nvcc --version                # Verify CUDA installation
```

2. **Configure GPU Architecture**:
   - Edit `Makefile` line 8: `ARCH = -arch=sm_XX`
   - Common values:
     - `sm_50`: GTX 750, M2000M (Maxwell)
     - `sm_75`: RTX 2000 series (Turing)
     - `sm_86`: RTX 3000 series (Ampere)
     - `sm_89`: RTX 4000 series (Ada Lovelace)

3. **Install Python Dependencies** (if using Python):
```bash
pip3 install numpy
# Optional for GPU acceleration:
pip3 install cupy-cuda11x  # or cupy-cuda12x
```

### Build Process

```bash
# Show all available commands
make help

# Clean previous builds (IMPORTANT: always clean before rebuilding)
make clean

# Build CUDA program
make all

# Build and run
make run

# Build shared library for Python integration
make lib
```

### Development Cycle

**When modifying C/CUDA code**:
```bash
make clean      # ALWAYS clean first to avoid stale builds
make all        # Rebuild
make run        # Test
```

**When modifying Python code**:
```bash
python3 q_learning_tictactoe.py    # Run directly, no compilation needed
```

### Running Programs

**Python Q-Learning**:
```bash
python3 q_learning_tictactoe.py
```

**CUDA Basic Simulation**:
```bash
make clean && make all
./cuda_tictactoe
```

**CUDA Interactive Game**:
```bash
nvcc -O3 -arch=sm_50 cuda_tictactoe_interactive.cu -o tictactoe
./tictactoe
```

**CUDA Q-Learning**:
```bash
nvcc -O3 -arch=sm_50 cuda_qlearning_tictactoe.cu -o cuda_qlearning
./cuda_qlearning
```

### Performance Profiling

```bash
make profile          # Using nvprof (deprecated but simple)
make profile_nsys     # Using nsys (modern, recommended)
make memcheck         # Check for memory errors
```

---

## Code Architecture

### Key Components

#### 1. Game State Representation

**Python** (`q_learning_tictactoe.py:20`):
```python
board = np.zeros(9, dtype=np.int8)  # 0=empty, 1=X, -1=O
```

**CUDA** (`cuda_tictactoe.cu:26-30`):
```c
typedef struct {
    char board[BOARD_SIZE];   // 0=empty, 1=X, -1=O
    char current_player;       // 1=X, -1=O
    char winner;               // 0=ongoing, 1=X, -1=O, 2=tie
} GameState;
```

#### 2. Q-Learning Components

**Q-Table Structure**:
- **Python**: `defaultdict(float)` mapping `(state, action) -> q_value`
- **CUDA**: Hash table with state hashing via base-3 representation

**Q-Value Update Formula** (`q_learning_tictactoe.py:120-130`):
```
Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]

Where:
- α (alpha) = learning rate (0.1)
- γ (gamma) = discount factor (0.95)
- r = reward (1=win, -1=loss, 0=continue)
- s = current state, s' = next state
- a = action, a' = next action
```

#### 3. CUDA Kernel Organization

**Device Functions** (GPU-only, called by kernels):
- `__device__ char check_winner(char* board, char player)` - Win detection
- `__device__ int get_available_moves(char* board, char* moves)` - Legal moves
- `__device__ long long hash_board(char* board)` - State hashing

**Global Kernels** (launched from CPU):
- `__global__ void simulate_games_kernel(...)` - Parallel game simulation
- `__global__ void init_random_states(...)` - RNG initialization

**Thread Organization**:
```c
int idx = blockIdx.x * blockDim.x + threadIdx.x;  // Unique thread ID
if (idx >= num_games) return;                      // Bounds check
```

#### 4. Memory Management Pattern

**Standard CUDA Workflow**:
```c
// 1. Allocate GPU memory
cudaMalloc(&d_data, size);

// 2. Copy host→device
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);

// 3. Launch kernel
kernel<<<grid_size, block_size>>>(d_data);

// 4. Copy device→host
cudaMemcpy(h_data, d_data, size, cudaMemcpyDeviceToHost);

// 5. Free GPU memory
cudaFree(d_data);
```

---

## Key Conventions & Standards

### Naming Conventions

**Variables**:
- `snake_case` for Python and C variables
- `d_prefix` for device (GPU) pointers: `d_games`, `d_wins`
- `h_prefix` for host (CPU) pointers: `h_games`, `h_wins`
- Descriptive names: `num_games` not `n`, `learning_rate` not `lr`

**Functions**:
- `snake_case` for all functions
- `_host` suffix for CPU versions: `check_winner_host()`
- `_kernel` suffix for CUDA kernels: `simulate_games_kernel()`

**Constants**:
- `UPPER_SNAKE_CASE` for defines: `BOARD_SIZE`, `BLOCK_SIZE`

### Code Style

**Indentation**: 4 spaces (no tabs)

**Comments**:
- Block comments for complex algorithms
- Inline comments for non-obvious operations
- CUDA kernels should have function header comments explaining purpose

**Error Handling**:
- Always check CUDA errors in production code
- Check array bounds before kernel access: `if (idx >= num_games) return;`

### CUDA-Specific Conventions

**Memory Qualifiers**:
- `__global__`: Kernel functions (called from CPU, run on GPU)
- `__device__`: Device functions (called from GPU, run on GPU)
- `__host__`: Host functions (default, explicit marking optional)
- `__shared__`: Shared memory within a block

**Grid/Block Sizing**:
- Block size: 256 or 512 threads (defined as `BLOCK_SIZE`)
- Grid size: `(num_elements + block_size - 1) / block_size` (ceiling division)

**Thread Safety**:
- Use `atomicAdd()` for shared counters
- Avoid race conditions on shared memory without synchronization

---

## AI Assistant Guidelines

### When Analyzing This Codebase

1. **Understand the Learning Context**: This is an educational project. Code clarity and teaching value are prioritized over extreme optimization.

2. **Respect the Dual Implementation**: Both Python and CUDA versions exist intentionally for comparison. Don't suggest removing one.

3. **GPU Architecture Awareness**: Always ask about target GPU when suggesting optimizations. `sm_50` (Maxwell) has different capabilities than `sm_89` (Ada).

4. **Build System**: Always recommend `make clean` before `make all` when modifying CUDA code.

### When Making Code Changes

**DO**:
- Preserve educational comments and explanations
- Maintain compatibility with sm_50 (oldest supported architecture)
- Test on both CPU and GPU implementations
- Update relevant documentation if changing core algorithms
- Use descriptive variable names for clarity
- Add bounds checking in CUDA kernels

**DON'T**:
- Remove teaching comments or simplify explanations
- Introduce dependencies on newer CUDA features without checking compute capability
- Make changes that break the Python-CUDA comparison
- Optimize at the expense of readability (this is a learning project)
- Skip the `make clean` step when rebuilding

### Common AI Assistant Tasks

#### Task 1: Adding New Features
```markdown
1. Implement in Python first (easier to debug)
2. Test thoroughly with q_learning_tictactoe.py
3. Port to CUDA once working
4. Profile to verify GPU speedup
5. Update CUDA_LEARNING_GUIDE.md if introducing new concepts
```

#### Task 2: Debugging CUDA Issues
```markdown
1. Check compute capability in Makefile matches GPU
2. Run: make memcheck
3. Add printf debugging (use carefully, can slow GPU)
4. Verify thread indexing: idx < num_elements
5. Check for race conditions on shared memory
```

#### Task 3: Performance Optimization
```markdown
1. Profile first: make profile_nsys
2. Identify bottleneck (memory, compute, sync)
3. Optimize most expensive operation
4. Measure improvement
5. Document tradeoffs in comments
```

#### Task 4: Explaining Code
```markdown
When explaining CUDA code:
- Start with high-level algorithm
- Explain thread organization (grid/block structure)
- Describe memory flow (host↔device)
- Walk through kernel logic step-by-step
- Compare to CPU version for clarity
```

### Suggesting Improvements

**Framework for Suggestions**:
```markdown
Current Approach: [describe existing code]
Limitation: [what could be better]
Proposed Change: [specific modification]
Educational Value: [what this teaches]
Tradeoffs: [complexity vs performance]
Implementation Difficulty: [easy/medium/hard]
```

**Example**:
> Current Approach: Using global memory for Q-table lookups
> Limitation: High memory latency on frequent accesses
> Proposed Change: Cache hot Q-values in shared memory
> Educational Value: Teaches memory hierarchy optimization
> Tradeoffs: Adds complexity, limited shared memory size
> Implementation Difficulty: Medium

---

## Build System (Makefile)

### Available Targets

| Target | Description | Use Case |
|--------|-------------|----------|
| `make help` | Show all commands | First time users |
| `make all` | Build CUDA program | Standard build |
| `make lib` | Build shared library | Python integration |
| `make run` | Build and execute | Quick testing |
| `make clean` | Remove artifacts | **Before every rebuild** |
| `make profile` | Profile with nvprof | Performance analysis |
| `make profile_nsys` | Profile with nsys | Modern profiling |
| `make memcheck` | Detect memory errors | Debugging |
| `make gpu_info` | Display GPU details | Check hardware |
| `make check_cuda` | Verify CUDA install | Troubleshooting |
| `make train_python` | Run Python trainer | CPU baseline |

### Critical Build Notes

**ALWAYS run `make clean` before `make all`** when changing C/CUDA source files. CUDA compiler caching can cause stale builds.

**Correct workflow**:
```bash
# Edit cuda_tictactoe.cu
make clean     # ← CRITICAL STEP
make all
make run
```

**Incorrect workflow** (may use stale code):
```bash
# Edit cuda_tictactoe.cu
make all       # ← DANGEROUS: might not pick up changes
```

### Customizing Build

**Change GPU Architecture** (`Makefile:8`):
```makefile
ARCH = -arch=sm_86  # Change to your GPU's compute capability
```

**Add Compiler Flags**:
```makefile
NVCCFLAGS = -O3 -std=c++11 -lineinfo  # Add -lineinfo for profiling
```

---

## Testing & Debugging

### Quick Verification Tests

**Test 1: GPU Availability**
```bash
nvidia-smi
# Should show GPU name, memory, driver version
```

**Test 2: CUDA Compilation**
```bash
make clean && make all
# Should compile without errors
```

**Test 3: Basic Execution**
```bash
./cuda_tictactoe
# Should simulate games and show results
```

**Test 4: Python Baseline**
```bash
python3 q_learning_tictactoe.py
# Should train agent and show learning progress
```

### Debugging CUDA Errors

**Common Error 1: "no CUDA-capable device"**
```bash
# Solution: Check driver installation
nvidia-smi
# If fails, reinstall NVIDIA drivers
```

**Common Error 2: "invalid device function"**
```bash
# Solution: Architecture mismatch
# Update Makefile ARCH to match your GPU
# Check with: nvidia-smi | grep "Tesla\|GeForce\|Quadro"
```

**Common Error 3: "out of memory"**
```bash
# Solution: Reduce batch size or problem size
# Check available memory: nvidia-smi
```

**Common Error 4: "kernel launch failed"**
```bash
# Solution: Check grid/block sizes
# Ensure: idx < num_elements in kernel
# Run: make memcheck
```

### Memory Debugging

```bash
# Detect memory leaks and invalid accesses
make memcheck

# Common issues:
# - Out-of-bounds array access
# - Uninitialized memory reads
# - Memory leaks (missing cudaFree)
```

### Performance Debugging

```bash
# Profile with modern tools
make profile_nsys

# Look for:
# - Kernel execution time
# - Memory transfer overhead
# - GPU occupancy percentage
# - Warp efficiency
```

---

## Performance Considerations

### Expected Performance Metrics

**Target Metrics** (on modern GPU like RTX 3060):
- Game simulation: >100,000 games/second
- Memory bandwidth: >80% utilized
- Kernel occupancy: >50%
- Warp efficiency: >70%

**Bottleneck Identification**:
1. If `games/sec < 10,000`: Check GPU compatibility, architecture flags
2. If `memory bandwidth < 50%`: Memory access pattern issues
3. If `occupancy < 30%`: Increase block size or reduce register usage

### Optimization Checklist

**Level 1: Basic Optimizations** (already implemented)
- [x] Parallel game simulation
- [x] Coalesced memory access
- [x] Atomic operations for counters
- [x] Proper thread indexing

**Level 2: Intermediate** (potential improvements)
- [ ] Shared memory for Q-table caching
- [ ] Parallel Q-value updates
- [ ] Warp-level primitives
- [ ] Stream parallelism for overlapping compute/transfer

**Level 3: Advanced** (for experienced CUDA developers)
- [ ] Custom hash table implementation
- [ ] Tensor Core utilization (if applicable)
- [ ] Multi-GPU support
- [ ] Persistent kernels

### Memory Access Patterns

**Good** (coalesced):
```c
// Adjacent threads access adjacent memory
data[idx] = value;
```

**Bad** (strided):
```c
// Threads access memory with gaps
data[idx * 1000] = value;
```

**Optimal Block Size**:
- Start with 256 threads per block
- Profile and test 128, 512, 1024
- Maximize occupancy without exceeding register limits

---

## Docker Environment

### Running in Docker (Reference from docs)

```bash
docker run --gpus all -it --rm \
  -v C:/cuda_dev/tick-tack-toe-cuda:/workspace \
  -w /workspace \
  nvidia/cuda:12.6.0-devel-ubuntu22.04 bash

# Inside container:
apt update && apt install -y python3 python3-pip
pip3 install cupy-cuda11x numpy --break-system-packages
nvidia-smi
python3 q_learning_tictactoe.py
```

---

## Extending the Project

### Ideas for Enhancement

1. **Larger Board Sizes**
   - Modify `BOARD_SIZE` constant
   - Adjust win-checking logic
   - Test memory scaling

2. **Different Games**
   - Connect Four (6x7 grid)
   - Checkers
   - Simple Chess positions

3. **Advanced RL Algorithms**
   - Deep Q-Network (DQN) with neural networks
   - Policy Gradient methods
   - Monte Carlo Tree Search (MCTS)

4. **Better Python-CUDA Integration**
   - Complete the ctypes wrapper in `python_cuda_integration.py`
   - Add Cython bindings for lower overhead
   - Use CuPy for GPU arrays directly

5. **Multi-GPU Support**
   - Distribute games across multiple GPUs
   - Aggregate Q-tables from different devices

---

## Troubleshooting Guide

### Issue: "make: nvcc: command not found"
**Solution**: CUDA not in PATH
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Issue: Program compiles but runs very slowly on GPU
**Checklist**:
1. Verify GPU is actually being used: `nvidia-smi` while running
2. Check architecture flag matches GPU
3. Ensure problem size is large enough (>10,000 games)
4. Profile to find bottleneck: `make profile_nsys`

### Issue: Q-learning not converging
**Checklist**:
1. Check learning rate (0.05-0.2 typical range)
2. Verify epsilon decay schedule
3. Ensure sufficient training episodes (>100,000)
4. Check reward signals are correct (+1 win, -1 loss, 0 ongoing)

### Issue: Python can't load CUDA library
**Solution**:
```bash
make lib                          # Build shared library
export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH
python3 python_cuda_integration.py
```

---

## Git Workflow

### Current Branch
Main development branch: `main`

### Committing Changes

**For AI Assistants**: When making changes, use descriptive commit messages:

```bash
# Good commit messages:
git commit -m "Optimize Q-table lookup with shared memory cache"
git commit -m "Fix out-of-bounds access in simulate_games_kernel"
git commit -m "Add profiling section to CLAUDE.md"

# Bad commit messages:
git commit -m "fixes"
git commit -m "update"
git commit -m "wip"
```

### Files to NOT Commit
- Compiled binaries: `cuda_tictactoe`, `tictactoe`
- Build artifacts: `*.o`, `*.so`
- Large data files: `*.pkl` (already committed, but no new ones)
- IDE configs: `.vscode/` settings (project-specific is OK)

**Recommended .gitignore** (currently missing):
```gitignore
# Binaries
cuda_tictactoe
tictactoe
*.o
*.so

# Training artifacts
*.pkl
*.dat

# IDE
.vscode/
.idea/
*.swp
*.swo

# Python
__pycache__/
*.pyc
.ipynb_checkpoints/

# Archives
*.zip
*.tar.gz
```

---

## Quick Reference Card

### Essential Commands
```bash
# Setup
nvidia-smi              # Check GPU
nvcc --version          # Check CUDA
make check_cuda         # Verify installation

# Build
make clean && make all  # Build CUDA program
make lib                # Build Python library

# Run
make run                # Run CUDA version
python3 q_learning_tictactoe.py  # Run Python version

# Debug
make memcheck           # Check memory errors
make profile_nsys       # Profile performance
nvidia-smi              # Monitor GPU usage

# Help
make help               # Show all targets
```

### File Quick Access
- Main CUDA kernel: `cuda_tictactoe.cu:99-200`
- Q-Learning logic: `q_learning_tictactoe.py:84-180`
- Win checking: `cuda_tictactoe.cu:44-64`
- Board hashing: `cuda_tictactoe.cu:85-92`

### Important Constants
```c
BOARD_SIZE = 9          // 3x3 grid
BLOCK_SIZE = 256        // Threads per block
LEARNING_RATE = 0.1     // Q-learning alpha
DISCOUNT_FACTOR = 0.95  // Q-learning gamma
```

---

## Learning Resources

### Internal Documentation
1. `README.md` - Quick start
2. `PROJECT_README.md` - Learning roadmap
3. `CUDA_LEARNING_GUIDE.md` - Comprehensive CUDA tutorial
4. This file - Development guide

### External Resources
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Reinforcement Learning Intro](http://incompleteideas.net/book/the-book.html) - Sutton & Barto

---

## Contact & Support

**Developer**: Reyburn Engineering
**Repository**: https://github.com/ReyburnEngineering/tick-tack-toe-cuda
**License**: MIT License (see LICENSE file)

---

## Changelog

### 2025-11-15
- Initial CLAUDE.md creation
- Comprehensive documentation of project structure
- Added build system reference
- Included debugging and troubleshooting guides
- Added AI assistant guidelines and conventions

---

**This guide is intended for AI coding assistants (like Claude, Copilot, etc.) to understand the codebase structure, conventions, and development workflows. It should be updated whenever significant changes are made to the project architecture or build system.**
