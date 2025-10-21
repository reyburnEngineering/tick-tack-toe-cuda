# Makefile for CUDA Tic Tac Toe Project

# Compiler
NVCC = nvcc

# Compiler flags
NVCCFLAGS = -O3 -std=c++11
ARCH = -arch=sm_50# Change based on your GPU (see guide)

# Target executable
TARGET = cuda_tictactoe

# Source files
CUDA_SRC = cuda_tictactoe.cu

# Default target
all: $(TARGET)

# Compile CUDA program
$(TARGET): $(CUDA_SRC)
	$(NVCC) $(NVCCFLAGS) $(ARCH) $< -o $@

# Build as shared library for Python integration
lib: $(CUDA_SRC)
	$(NVCC) $(NVCCFLAGS) $(ARCH) --shared -Xcompiler -fPIC $< -o lib$(TARGET).so

# Run the program
run: $(TARGET)
	./$(TARGET)

# Profile with nvprof (deprecated but simple)
profile: $(TARGET)
	nvprof ./$(TARGET)

# Profile with nsys (modern tool)
profile_nsys: $(TARGET)
	nsys profile --stats=true ./$(TARGET)

# Check for memory errors
memcheck: $(TARGET)
	cuda-memcheck ./$(TARGET)

# Check GPU info
gpu_info:
	nvidia-smi
	
# Check CUDA installation
check_cuda:
	@echo "Checking CUDA installation..."
	@which nvcc || echo "CUDA compiler not found!"
	@nvcc --version || echo "Cannot run nvcc!"

# Clean build artifacts
clean:
	rm -f $(TARGET) lib$(TARGET).so *.o

# Run Python Q-Learning trainer
train_python:
	python3 q_learning_tictactoe.py

# Help target
help:
	@echo "CUDA Tic Tac Toe Makefile"
	@echo "========================="
	@echo "Available targets:"
	@echo "  make all          - Build CUDA program (default)"
	@echo "  make lib          - Build as shared library for Python"
	@echo "  make run          - Build and run CUDA program"
	@echo "  make profile      - Profile with nvprof"
	@echo "  make profile_nsys - Profile with nsys (recommended)"
	@echo "  make memcheck     - Check for memory errors"
	@echo "  make gpu_info     - Show GPU information"
	@echo "  make check_cuda   - Verify CUDA installation"
	@echo "  make train_python - Run Python Q-Learning trainer"
	@echo "  make clean        - Remove build artifacts"
	@echo ""
	@echo "To change GPU architecture, edit ARCH variable in Makefile"
	@echo "Common values: sm_75 (RTX 2000), sm_86 (RTX 3000), sm_89 (RTX 4000)"

.PHONY: all lib run profile profile_nsys memcheck gpu_info check_cuda clean train_python help
