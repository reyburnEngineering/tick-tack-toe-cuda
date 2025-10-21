/*
 * CUDA-Accelerated Tic Tac Toe Training - Interactive Version
 * 
 * Features:
 * - Play against AI
 * - Train AI with parallel simulations
 * - Interactive command-line interface
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

#define BOARD_SIZE 9
#define BLOCK_SIZE 256

// Game state structure
typedef struct {
    char board[BOARD_SIZE];  // 0 = empty, 1 = X, -1 = O
    char current_player;      // 1 = X, -1 = O
    char winner;              // 0 = ongoing, 1 = X wins, -1 = O wins, 2 = tie
} GameState;


/*
 * CUDA KERNEL: Check if a player has won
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
 * HOST VERSION: Check winner (CPU)
 */
char check_winner_host(char* board, char player) {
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
 * HOST VERSION: Get available moves (CPU)
 */
int get_available_moves_host(char* board, char* moves) {
    int count = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        if (board[i] == 0) {
            moves[count++] = i;
        }
    }
    return count;
}


/*
 * Display the board
 */
void print_board(char* board) {
    printf("\n");
    for (int row = 0; row < 3; row++) {
        printf(" ");
        for (int col = 0; col < 3; col++) {
            int idx = row * 3 + col;
            char symbol;
            if (board[idx] == 0) {
                symbol = ' ';
            } else if (board[idx] == 1) {
                symbol = 'X';
            } else {
                symbol = 'O';
            }
            printf("%c", symbol);
            if (col < 2) printf(" | ");
        }
        printf("\n");
        if (row < 2) {
            printf("---+---+---\n");
        }
    }
    printf("\n");
}


/*
 * Display board with position numbers
 */
void print_board_positions() {
    printf("\nBoard positions:\n");
    printf(" 1 | 2 | 3\n");
    printf("---+---+---\n");
    printf(" 4 | 5 | 6\n");
    printf("---+---+---\n");
    printf(" 7 | 8 | 9\n\n");
}


/*
 * Simple AI: Random move selection
 */
char get_ai_move(char* board) {
    char moves[BOARD_SIZE];
    int num_moves = get_available_moves_host(board, moves);
    
    if (num_moves == 0) return -1;
    
    // Random selection
    int random_idx = rand() % num_moves;
    return moves[random_idx];
}


/*
 * Play interactive game against AI
 */
void play_interactive() {
    srand(time(NULL));
    
    GameState game;
    for (int i = 0; i < BOARD_SIZE; i++) {
        game.board[i] = 0;
    }
    game.current_player = 1;  // X starts (human)
    game.winner = 0;
    
    printf("\n========================================\n");
    printf("   Tic Tac Toe: Human vs AI\n");
    printf("========================================\n");
    printf("You are X, AI is O\n");
    print_board_positions();
    
    char moves[BOARD_SIZE];
    
    while (game.winner == 0) {
        print_board(game.board);
        
        if (game.current_player == 1) {
            // Human's turn
            int num_moves = get_available_moves_host(game.board, moves);
            
            if (num_moves == 0) {
                game.winner = 2;  // Tie
                break;
            }
            
            printf("Your turn (X)!\n");
            printf("Available positions: ");
            for (int i = 0; i < num_moves; i++) {
                printf("%d ", moves[i] + 1);
            }
            printf("\n");
            
            int position;
            int valid = 0;
            while (!valid) {
                printf("Enter position (1-9): ");
                if (scanf("%d", &position) != 1) {
                    printf("Invalid input! Please enter a number.\n");
                    while(getchar() != '\n'); // Clear input buffer
                    continue;
                }
                
                position--; // Convert to 0-indexed
                
                if (position < 0 || position >= BOARD_SIZE) {
                    printf("Invalid position! Choose 1-9.\n");
                    continue;
                }
                
                if (game.board[position] != 0) {
                    printf("That position is taken! Try again.\n");
                    continue;
                }
                
                valid = 1;
            }
            
            game.board[position] = 1;
            
        } else {
            // AI's turn
            printf("AI is thinking...\n");
            
            char ai_move = get_ai_move(game.board);
            if (ai_move == -1) {
                game.winner = 2;  // Tie
                break;
            }
            
            game.board[ai_move] = -1;
            printf("AI plays position: %d\n", ai_move + 1);
        }
        
        // Check for winner
        if (check_winner_host(game.board, game.current_player)) {
            game.winner = game.current_player;
            break;
        }
        
        // Switch player
        game.current_player = -game.current_player;
    }
    
    // Show final board
    print_board(game.board);
    
    // Announce result
    printf("========================================\n");
    if (game.winner == 1) {
        printf("🎉 YOU WIN! Congratulations!\n");
    } else if (game.winner == -1) {
        printf("🤖 AI WINS! Better luck next time!\n");
    } else {
        printf("🤝 It's a TIE! Good game!\n");
    }
    printf("========================================\n\n");
}


/*
 * CUDA KERNEL: Simulate multiple Tic Tac Toe games in parallel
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
        
        // Random move selection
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

    // Update statistics using atomic operations
    if (game->winner == 1) {
        atomicAdd(wins_x, 1);
    } else if (game->winner == -1) {
        atomicAdd(wins_o, 1);
    } else {
        atomicAdd(ties, 1);
    }
}


/*
 * CUDA KERNEL: Initialize random states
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


/*
 * Main menu
 */
void show_menu() {
    printf("\n========================================\n");
    printf("   CUDA Tic Tac Toe\n");
    printf("========================================\n");
    printf("1. Play against AI\n");
    printf("2. Train AI (run simulations)\n");
    printf("3. Quick benchmark (1M games)\n");
    printf("4. Exit\n");
    printf("========================================\n");
    printf("Choose option: ");
}


int main(int argc, char** argv) {
    printf("=== CUDA Tic Tac Toe Interactive ===\n\n");
    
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
    printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
    
    // Check for command line arguments
    if (argc > 1) {
        if (strcmp(argv[1], "play") == 0) {
            // Direct play mode
            while (1) {
                play_interactive();
                
                printf("Play again? (y/n): ");
                char answer;
                scanf(" %c", &answer);
                if (answer != 'y' && answer != 'Y') {
                    break;
                }
            }
            printf("Thanks for playing!\n");
            return 0;
        } else if (strcmp(argv[1], "train") == 0) {
            // Training mode
            int game_counts[] = {1000000, 2000000, 3000000, 4000000, 5000000};
            
            for (int i = 0; i < 5; i++) {
                printf("\n--- Simulation %d ---\n", i + 1);
                run_parallel_simulations(game_counts[i]);
            }
            return 0;
        } else if (strcmp(argv[1], "benchmark") == 0) {
            printf("\n--- Quick Benchmark ---\n");
            run_parallel_simulations(1000000);
            return 0;
        }
    }
    
    // Interactive menu mode
    while (1) {
        show_menu();
        
        int choice;
        if (scanf("%d", &choice) != 1) {
            printf("Invalid input!\n");
            while(getchar() != '\n'); // Clear buffer
            continue;
        }
        
        switch (choice) {
            case 1:
                play_interactive();
                break;
                
            case 2: {
                printf("\nHow many games to simulate?\n");
                printf("1. 1 Million\n");
                printf("2. 5 Million\n");
                printf("3. Custom\n");
                printf("Choice: ");
                
                int train_choice;
                scanf("%d", &train_choice);
                
                int num_games;
                if (train_choice == 1) {
                    num_games = 1000000;
                } else if (train_choice == 2) {
                    num_games = 5000000;
                } else {
                    printf("Enter number of games: ");
                    scanf("%d", &num_games);
                }
                
                printf("\n--- Training ---\n");
                run_parallel_simulations(num_games);
                break;
            }
                
            case 3:
                printf("\n--- Quick Benchmark ---\n");
                run_parallel_simulations(1000000);
                break;
                
            case 4:
                printf("Goodbye!\n");
                return 0;
                
            default:
                printf("Invalid choice!\n");
        }
    }
    
    return 0;
}
