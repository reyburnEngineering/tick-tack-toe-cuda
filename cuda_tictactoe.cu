/*
 * CUDA-Accelerated Tic Tac Toe Training
 * 
 * This demonstrates key CUDA concepts:
 * - Kernel functions that run on GPU
 * - Memory management (cudaMalloc, cudaMemcpy)
 * - Thread organization (blocks and grids)
 * - Parallel game simulation
 * 
 * Copyright (c) 2025 Reyburn Engineering
 * Licensed under the MIT License
 * 
 * https://github.com/ReyburnEngineering/cuda-tictactoe
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define BOARD_SIZE 9
#define BLOCK_SIZE 256

// Game state structure
typedef struct {
    char board[BOARD_SIZE];  // 0 = empty, 1 = X, -1 = O
    char current_player;      // 1 = X, -1 = O
    char winner;              // 0 = ongoing, 1 = X wins, -1 = O wins, 2 = tie
} GameState;

// Q-table entry structure
typedef struct {
    long long state_hash;  // Hash of board state
    char action;           // Action taken (0-8)
    float q_value;         // Q-value for this state-action pair
} QEntry;


/*
 * CUDA KERNEL: Check if a player has won
 * This runs on the GPU for each game state
 */
__device__ char check_winner(char* board, char player) {
    // Check rows
    for (int i = 0; i < 3; i++) {
        if (board[i*3] == player && board[i*3+1] == player && board[i*3+2] == player)
            return 1;
    }
    
    // Check columns
    for (int i = 0; i < 3; i++) {
        if (board[i] == player && board[i+3] == player && board[i+6] == player)
            return 1;
    }
    
    // Check diagonals
    if (board[0] == player && board[4] == player && board[8] == player)
        return 1;
    if (board[2] == player && board[4] == player && board[6] == player)
        return 1;
    
    return 0;
}


/*
 * CUDA KERNEL: Get available moves
 */
__device__ int get_available_moves(char* board, char* moves) {
    int count = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        if (board[i] == 0) {
            moves[count++] = i;
        }
    }
    return count;
}


/*
 * CUDA KERNEL: Hash function for board state
 * Converts board state to a unique number for Q-table lookup
 */
__device__ long long hash_board(char* board) {
    long long hash = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        // Use base-3 representation: 0=empty, 1=X, 2=O
        hash = hash * 3 + (board[i] + 1);
    }
    return hash;
}


/*
 * CUDA KERNEL: Simulate multiple Tic Tac Toe games in parallel
 * Each thread simulates one complete game
 */
__global__ void simulate_games_kernel(
    GameState* games,
    int num_games,
    curandState* rand_states,
    int* wins_x,
    int* wins_o,
    int* ties
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_games) return;
    
    // Initialize random state for this thread
    curand_init(1234, idx, 0, &rand_states[idx]);
    
    // Initialize game
    GameState* game = &games[idx];
    for (int i = 0; i < BOARD_SIZE; i++) {
        game->board[i] = 0;
    }
    game->current_player = 1;  // X starts
    game->winner = 0;
    
    // Play the game
    char moves[BOARD_SIZE];
    while (game->winner == 0) {
        // Get available moves
        int num_moves = get_available_moves(game->board, moves);
        
        if (num_moves == 0) {
            game->winner = 2;  // Tie
            break;
        }
        
        // Random move selection (epsilon-greedy would go here with Q-table)
        int random_idx = curand(&rand_states[idx]) % num_moves;
        char move = moves[random_idx];
        
        // Make the move
        game->board[move] = game->current_player;
        
        // Check for winner
        if (check_winner(game->board, game->current_player)) {
            game->winner = game->current_player;
            break;
        }
        
        // Switch player
        game->current_player = -game->current_player;
    }

    // Update statistics using atomic operations (thread-safe)
    if (game->winner == 1) {
        atomicAdd(wins_x, 1);
    } else if (game->winner == -1) {
        atomicAdd(wins_o, 1);
    } else {
        atomicAdd(ties, 1);
    }
}


/*
 * CUDA KERNEL: Initialize random states for each thread
 */
__global__ void init_random_states(curandState* states, int n, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}


/*
 * HOST FUNCTION: Run parallel game simulations
 */
void run_parallel_simulations(int num_games) {
    printf("Initializing CUDA for %d parallel games...\n", num_games);
    
    // Calculate grid and block dimensions
    int num_blocks = (num_games + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    printf("Using %d blocks with %d threads each\n", num_blocks, BLOCK_SIZE);
    
    // Allocate device memory
    GameState* d_games;
    curandState* d_rand_states;
    int *d_wins_x, *d_wins_o, *d_ties;
    
    cudaMalloc(&d_games, num_games * sizeof(GameState));
    cudaMalloc(&d_rand_states, num_games * sizeof(curandState));
    cudaMalloc(&d_wins_x, sizeof(int));
    cudaMalloc(&d_wins_o, sizeof(int));
    cudaMalloc(&d_ties, sizeof(int));
    
    // Initialize statistics to 0
    int zero = 0;
    cudaMemcpy(d_wins_x, &zero, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wins_o, &zero, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ties, &zero, sizeof(int), cudaMemcpyHostToDevice);
    
    // Initialize random states
    init_random_states<<<num_blocks, BLOCK_SIZE>>>(d_rand_states, num_games, time(NULL));
    
    // Launch kernel to simulate games
    printf("Launching kernel...\n");
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    simulate_games_kernel<<<num_blocks, BLOCK_SIZE>>>(
        d_games, num_games, d_rand_states, d_wins_x, d_wins_o, d_ties
    );
    cudaEventRecord(stop);
    
    // Wait for kernel to finish
    cudaDeviceSynchronize();
    
    // Calculate elapsed time
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    // Copy results back to host
    int wins_x, wins_o, ties;
    cudaMemcpy(&wins_x, d_wins_x, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&wins_o, d_wins_o, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&ties, d_ties, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Print results
    printf("\n=== Results ===\n");
    printf("Games simulated: %d\n", num_games);
    printf("X wins: %d (%.2f%%)\n", wins_x, 100.0 * wins_x / num_games);
    printf("O wins: %d (%.2f%%)\n", wins_o, 100.0 * wins_o / num_games);
    printf("Ties: %d (%.2f%%)\n", ties, 100.0 * ties / num_games);
    printf("\nTime elapsed: %.3f ms\n", milliseconds);
    printf("Games per second: %.0f\n", num_games / (milliseconds / 1000.0));
    
    // Free device memory
    cudaFree(d_games);
    cudaFree(d_rand_states);
    cudaFree(d_wins_x);
    cudaFree(d_wins_o);
    cudaFree(d_ties);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}



int main(int argc, char** argv) {
    printf("=== CUDA Tic Tac Toe Parallel Simulation ===\n\n");
    
    // Check for CUDA-capable device
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    
    if (deviceCount == 0) {
        printf("No CUDA-capable device found!\n");
        return 1;
    }
    
    // Print device information
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Using GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Max threads per block: %d\n\n", prop.maxThreadsPerBlock);
    
    // Run simulations with different sizes
    int game_counts[] = {1000000, 2000000, 3000000, 4000000, 5000000 };
    
    for (int i = 0; i < 5; i++) {
        printf("\n--- Simulation %d ---\n", i + 1);
        run_parallel_simulations(game_counts[i]);
    }
    
    return 0;
}
