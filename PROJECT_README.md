# 🎮 Learn CUDA with Tic Tac Toe AI

A hands-on project to learn CUDA programming by building a GPU-accelerated reinforcement learning agent that learns to play Tic Tac Toe.

## 🎯 Project Goals

- **Learn Q-Learning**: Understand reinforcement learning fundamentals
- **Master CUDA**: GPU programming with real-world application
- **Performance**: Train AI 100-1000x faster with GPU acceleration
- **Integration**: Combine Python flexibility with CUDA speed

## 📁 Project Structure

```
tic-tac-toe-cuda/
├── tic_tac_toe.py              # Interactive game (play against human/AI)
├── q_learning_tictactoe.py     # CPU-based Q-Learning implementation
├── cuda_tictactoe.cu           # GPU-accelerated game simulation
├── python_cuda_integration.py  # Python↔CUDA bridge example
├── CUDA_LEARNING_GUIDE.md      # Comprehensive CUDA tutorial
├── Makefile                    # Build automation
└── PROJECT_README.md           # This file
```

## 🚀 Quick Start

### Prerequisites

### Run Docker:

docker run --gpus all -it --rm -v C:/cuda_dev/tick-tack-toe-cuda:/workspace -w /workspace nvidia/cuda:12.6.0-devel-ubuntu22.04 bash
# Install Python and dependencies
apt update && apt install -y python3 python3-pip
# Install CuPy (for your M2000M with sm_50)
pip3 install cupy-cuda11x numpy --break-system-packages
# Verify GPU
nvidia-smi
python3 -c "import cupy as cp; print(f'GPU detected: {cp.cuda.Device()}')"
# List your files
ls -la
# Run training!
python3 tictactoe_cuda.py


```bash
# Check if you have an NVIDIA GPU
nvidia-smi

# Check if CUDA is installed
nvcc --version
```

### 1. Play Tic Tac Toe
```bash
python3 tic_tac_toe.py
```

### 2. Train Q-Learning Agent (CPU)
```bash
python3 q_learning_tictactoe.py
```

### 3. GPU-Accelerated Training (CUDA)
```bash
make
./cuda_tictactoe
```

### 4. Explore the Learning Guide
```bash
cat CUDA_LEARNING_GUIDE.md
```

## 📊 Performance: CPU vs GPU

| Method | Games/Second | 1M Games |
|--------|-------------|----------|
| Python (CPU) | ~100 | ~2.7 hours |
| CUDA (GPU) | ~100,000+ | ~10 seconds |
| **Speedup** | **~1000x** | **~1000x** |

## 📚 Learning Path (4 Weeks)

**Week 1**: Python Q-Learning basics
**Week 2**: CUDA fundamentals  
**Week 3**: Optimization techniques
**Week 4**: Full integration

See `CUDA_LEARNING_GUIDE.md` for detailed curriculum.

## 🛠️ Make Commands

```bash
make help          # Show all commands
make run           # Build and run CUDA program
make profile       # Profile performance
make clean         # Clean build artifacts
```

## 📖 Key Documentation

- **`CUDA_LEARNING_GUIDE.md`** - Complete CUDA tutorial
- **`python_cuda_integration.py`** - Python↔CUDA integration

---

**Start learning CUDA today!** 🚀
