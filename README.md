# CUDA Tic Tac Toe with Q-Learning

GPU-accelerated Tic Tac Toe with real Q-learning AI

**Developed by Reyburn Engineering**

## Features
- CUDA-accelerated parallel game simulations
- Real Q-learning that improves over time
- Interactive gameplay against trained AI
- 5M+ games per second on modern GPUs

## Start here:
1. See CUDA_Learning_Guide.md. Section 5 has the getting started for a docker or Ubuntu (installing Python etc...)
2. Run q_learning_tictactoe.py. Play around with it and see what it does! When you get bored, go to step 3.
3. Run the make file with the 'make all' then 'make run' command to compile cuda_ticktactoe_interactive.cu. This should be similar to the python version. Play around!
   Note0: Update the make file with you GPU compute capability (sm_XX) codes. See CUDA_LEARNING_GUIDE.md for more details.
   Note1: if you're playing around with the C code, be sure to run a 'make clean' command before running 'make all'. 

## License

MIT License - Copyright (c) 2025 Reyburn Engineering

See [LICENSE](LICENSE) for details.
