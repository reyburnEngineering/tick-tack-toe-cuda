/*
 * CUDA-Accelerated Tic Tac Toe with Q-Learning
 * 
 * This version actually LEARNS through Q-learning:
 * - Trains via parallel self-play on GPU
 * - Updates Q-values based on game outcomes
 * - Saves/loads trained Q-table
 * - AI gets smarter over time!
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
#include <string.h>
#include <math.h>

#define BOARD_SIZE 9
#define BLOCK_SIZE 256
#define Q_TABLE_SIZE 10000  // Hash table size for Q-values
#define MAX_STATES 20000    // Maximum number of unique states

// Q-Learning parameters
#define LEARNING_RATE 0.1f
#define DISCOUNT_FACTOR 0.95f
#define EPSILON_START 1.0f
#define EPSILON_MIN 0.01f
#define EPSILON_DECAY 0.9995f

// Game state structure
typedef struct {
    char board[BOARD_SIZE];
    char current_player;
    char winner;
} GameState;

// Q-table entry
typedef struct {
    long long state_hash;
    float q_values[BOARD_SIZE];  // Q-value for each action
    int visit_count;
} QEntry;


/*
 * CUDA DEVICE FUNCTIONS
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

__device__ int get_available_moves(char* board, char* moves) {
    int count = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        if (board[i] == 0) {
            moves[count++] = i;
        }
    }
    return count;
}

__device__ long long hash_board(char* board) {
    long long hash = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        hash = hash * 3 + (board[i] + 1);
    }
    return hash;
}

// Find Q-entry in table (simple linear probing)
__device__ int find_q_entry(QEntry* q_table, long long state_hash, int table_size) {
    int idx = state_hash % table_size;
    int start_idx = idx;
    
    while (1) {
        if (q_table[idx].state_hash == state_hash || q_table[idx].state_hash == -1) {
            return idx;
        }
        idx = (idx + 1) % table_size;
        if (idx == start_idx) return -1;  // Table full
    }
}

// Get Q-value for state-action pair
__device__ float get_q_value(QEntry* q_table, long long state_hash, char action, int table_size) {
    int idx = find_q_entry(q_table, state_hash, table_size);
    if (idx == -1) return 0.0f;
    
    if (q_table[idx].state_hash == state_hash) {
        return q_table[idx].q_values[action];
    }
    return 0.0f;
}

// Update Q-value for state-action pair
__device__ void update_q_value(QEntry* q_table, long long state_hash, char action, 
                                float new_value, int table_size) {
    int idx = find_q_entry(q_table, state_hash, table_size);
    if (idx == -1) return;
    
    if (q_table[idx].state_hash == -1) {
        // Initialize new entry
        q_table[idx].state_hash = state_hash;
        for (int i = 0; i < BOARD_SIZE; i++) {
            q_table[idx].q_values[i] = 0.0f;
        }
        q_table[idx].visit_count = 0;
    }
    
    q_table[idx].q_values[action] = new_value;
    q_table[idx].visit_count++;
}

// Get best action from Q-values (exploitation)
__device__ char get_best_action(QEntry* q_table, char* board, char* moves, 
                                 int num_moves, int table_size) {
    long long state_hash = hash_board(board);
    
    float best_q = -1e10f;
    char best_action = moves[0];
    
    for (int i = 0; i < num_moves; i++) {
        float q = get_q_value(q_table, state_hash, moves[i], table_size);
        if (q > best_q) {
            best_q = q;
            best_action = moves[i];
        }
    }
    
    return best_action;
}


/*
 * CUDA KERNEL: Q-Learning Training
 */
__global__ void train_q_learning_kernel(
    GameState* games,
    QEntry* q_table,
    int num_games,
    int table_size,
    curandState* rand_states,
    float epsilon,
    int* wins_x,
    int* wins_o,
    int* ties
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_games) return;
    
    curand_init(1234 + idx, idx, 0, &rand_states[idx]);
    
    GameState* game = &games[idx];
    for (int i = 0; i < BOARD_SIZE; i++) {
        game->board[i] = 0;
    }
    game->current_player = 1;
    game->winner = 0;
    
    // Store history for Q-learning updates
    long long state_history[20];
    char action_history[20];
    int history_len = 0;
    
    char moves[BOARD_SIZE];
    
    while (game->winner == 0 && history_len < 20) {
        int num_moves = get_available_moves(game->board, moves);
        if (num_moves == 0) {
            game->winner = 2;
            break;
        }
        
        // Store current state
        long long current_state = hash_board(game->board);
        state_history[history_len] = current_state;
        
        // Epsilon-greedy action selection
        char action;
        float rand_val = curand_uniform(&rand_states[idx]);
        if (rand_val < epsilon) {
            // Explore: random move
            int random_idx = curand(&rand_states[idx]) % num_moves;
            action = moves[random_idx];
        } else {
            // Exploit: best Q-value move
            action = get_best_action(q_table, game->board, moves, num_moves, table_size);
        }
        
        action_history[history_len] = action;
        history_len++;
        
        // Make move
        game->board[action] = game->current_player;
        
        // Check winner
        if (check_winner(game->board, game->current_player)) {
            game->winner = game->current_player;
            break;
        }
        
        game->current_player = -game->current_player;
    }
    
    // Determine reward
    float final_reward;
    if (game->winner == 1) {
        final_reward = 1.0f;
        atomicAdd(wins_x, 1);
    } else if (game->winner == -1) {
        final_reward = -1.0f;
        atomicAdd(wins_o, 1);
    } else {
        final_reward = 0.0f;
        atomicAdd(ties, 1);
    }
    
    // Q-learning updates (backward through game)
    float discounted_reward = final_reward;
    for (int i = history_len - 1; i >= 0; i--) {
        long long state = state_history[i];
        char action = action_history[i];
        
        // Get current Q-value
        float old_q = get_q_value(q_table, state, action, table_size);
        
        // Q-learning update: Q(s,a) = Q(s,a) + α[R + γ·max(Q(s',a')) - Q(s,a)]
        // Simplified: Q(s,a) = Q(s,a) + α[R - Q(s,a)]
        float new_q = old_q + LEARNING_RATE * (discounted_reward - old_q);
        
        update_q_value(q_table, state, action, new_q, table_size);
        
        // Discount reward for previous states
        discounted_reward *= DISCOUNT_FACTOR;
        
        // Alternate sign for opponent's perspective
        discounted_reward = -discounted_reward;
    }
}


__global__ void init_q_table(QEntry* q_table, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        q_table[idx].state_hash = -1;
        q_table[idx].visit_count = 0;
        for (int i = 0; i < BOARD_SIZE; i++) {
            q_table[idx].q_values[i] = 0.0f;
        }
    }
}

__global__ void init_random_states(curandState* states, int n, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}


/*
 * HOST FUNCTIONS
 */

// Host versions for interactive play
char check_winner_host(char* board, char player) {
    for (int i = 0; i < 3; i++) {
        if (board[i*3] == player && board[i*3+1] == player && board[i*3+2] == player)
            return 1;
    }
    for (int i = 0; i < 3; i++) {
        if (board[i] == player && board[i+3] == player && board[i+6] == player)
            return 1;
    }
    if (board[0] == player && board[4] == player && board[8] == player)
        return 1;
    if (board[2] == player && board[4] == player && board[6] == player)
        return 1;
    return 0;
}

int get_available_moves_host(char* board, char* moves) {
    int count = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        if (board[i] == 0) {
            moves[count++] = i;
        }
    }
    return count;
}

long long hash_board_host(char* board) {
    long long hash = 0;
    for (int i = 0; i < BOARD_SIZE; i++) {
        hash = hash * 3 + (board[i] + 1);
    }
    return hash;
}

void print_board(char* board) {
    printf("\n");
    for (int row = 0; row < 3; row++) {
        printf(" ");
        for (int col = 0; col < 3; col++) {
            int idx = row * 3 + col;
            char symbol = (board[idx] == 0) ? ' ' : (board[idx] == 1 ? 'X' : 'O');
            printf("%c", symbol);
            if (col < 2) printf(" | ");
        }
        printf("\n");
        if (row < 2) printf("---+---+---\n");
    }
    printf("\n");
}

void print_board_positions() {
    printf("\nBoard positions:\n");
    printf(" 1 | 2 | 3\n");
    printf("---+---+---\n");
    printf(" 4 | 5 | 6\n");
    printf("---+---+---\n");
    printf(" 7 | 8 | 9\n\n");
}

// Get AI move using Q-table
char get_ai_move_trained(QEntry* h_q_table, char* board, int table_size) {
    char moves[BOARD_SIZE];
    int num_moves = get_available_moves_host(board, moves);
    
    if (num_moves == 0) return -1;
    
    long long state_hash = hash_board_host(board);
    
    // Find best action from Q-table
    float best_q = -1e10f;
    char best_action = moves[0];
    
    for (int i = 0; i < num_moves; i++) {
        char action = moves[i];
        
        // Find Q-entry
        int idx = state_hash % table_size;
        int start_idx = idx;
        float q_value = 0.0f;
        
        while (1) {
            if (h_q_table[idx].state_hash == state_hash) {
                q_value = h_q_table[idx].q_values[action];
                break;
            }
            if (h_q_table[idx].state_hash == -1) break;
            
            idx = (idx + 1) % table_size;
            if (idx == start_idx) break;
        }
        
        if (q_value > best_q) {
            best_q = q_value;
            best_action = action;
        }
    }
    
    return best_action;
}


/*
 * Train Q-learning AI
 */
void train_ai(QEntry** h_q_table, int num_episodes, int games_per_episode) {
    printf("\n=== Training Q-Learning AI ===\n");
    printf("Episodes: %d\n", num_episodes);
    printf("Games per episode: %d\n", games_per_episode);
    printf("Total games: %d\n\n", num_episodes * games_per_episode);
    
    // Allocate Q-table
    *h_q_table = (QEntry*)malloc(Q_TABLE_SIZE * sizeof(QEntry));
    for (int i = 0; i < Q_TABLE_SIZE; i++) {
        (*h_q_table)[i].state_hash = -1;
        (*h_q_table)[i].visit_count = 0;
        for (int j = 0; j < BOARD_SIZE; j++) {
            (*h_q_table)[i].q_values[j] = 0.0f;
        }
    }
    
    // Allocate GPU memory
    QEntry* d_q_table;
    GameState* d_games;
    curandState* d_rand_states;
    int *d_wins_x, *d_wins_o, *d_ties;
    
    cudaMalloc(&d_q_table, Q_TABLE_SIZE * sizeof(QEntry));
    cudaMalloc(&d_games, games_per_episode * sizeof(GameState));
    cudaMalloc(&d_rand_states, games_per_episode * sizeof(curandState));
    cudaMalloc(&d_wins_x, sizeof(int));
    cudaMalloc(&d_wins_o, sizeof(int));
    cudaMalloc(&d_ties, sizeof(int));
    
    // Initialize Q-table on GPU
    int init_blocks = (Q_TABLE_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;
    init_q_table<<<init_blocks, BLOCK_SIZE>>>(d_q_table, Q_TABLE_SIZE);
    cudaDeviceSynchronize();
    
    int num_blocks = (games_per_episode + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    float epsilon = EPSILON_START;
    
    for (int episode = 0; episode < num_episodes; episode++) {
        // Reset counters
        int zero = 0;
        cudaMemcpy(d_wins_x, &zero, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wins_o, &zero, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ties, &zero, sizeof(int), cudaMemcpyHostToDevice);
        
        // Train
        train_q_learning_kernel<<<num_blocks, BLOCK_SIZE>>>(
            d_games, d_q_table, games_per_episode, Q_TABLE_SIZE,
            d_rand_states, epsilon, d_wins_x, d_wins_o, d_ties
        );
        cudaDeviceSynchronize();
        
        // Copy Q-table back periodically
        if (episode % 10 == 0) {
            cudaMemcpy(*h_q_table, d_q_table, Q_TABLE_SIZE * sizeof(QEntry), 
                      cudaMemcpyDeviceToHost);
        }
        
        // Get results
        int wins_x, wins_o, ties;
        cudaMemcpy(&wins_x, d_wins_x, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&wins_o, d_wins_o, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&ties, d_ties, sizeof(int), cudaMemcpyDeviceToHost);
        
        // Decay epsilon
        epsilon = fmaxf(EPSILON_MIN, epsilon * EPSILON_DECAY);
        
        if ((episode + 1) % 10 == 0 || episode == 0) {
            float total = wins_x + wins_o + ties;
            printf("Episode %3d/%d | X: %5d (%.1f%%) | O: %5d (%.1f%%) | Tie: %5d (%.1f%%) | ε: %.3f\n",
                   episode + 1, num_episodes,
                   wins_x, 100.0f * wins_x / total,
                   wins_o, 100.0f * wins_o / total,
                   ties, 100.0f * ties / total,
                   epsilon);
        }
    }
    
    // Final Q-table copy
    cudaMemcpy(*h_q_table, d_q_table, Q_TABLE_SIZE * sizeof(QEntry), 
              cudaMemcpyDeviceToHost);
    
    printf("\n✓ Training complete!\n");
    
    // Count learned states
    int learned_states = 0;
    for (int i = 0; i < Q_TABLE_SIZE; i++) {
        if ((*h_q_table)[i].state_hash != -1) {
            learned_states++;
        }
    }
    printf("✓ Learned %d unique states\n", learned_states);
    
    cudaFree(d_q_table);
    cudaFree(d_games);
    cudaFree(d_rand_states);
    cudaFree(d_wins_x);
    cudaFree(d_wins_o);
    cudaFree(d_ties);
}

// Save Q-table to file
void save_q_table(QEntry* q_table, const char* filename) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        printf("Error saving Q-table!\n");
        return;
    }
    fwrite(q_table, sizeof(QEntry), Q_TABLE_SIZE, f);
    fclose(f);
    printf("✓ Q-table saved to %s\n", filename);
}

// Load Q-table from file
QEntry* load_q_table(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("No saved Q-table found.\n");
        return NULL;
    }
    
    QEntry* q_table = (QEntry*)malloc(Q_TABLE_SIZE * sizeof(QEntry));
    size_t read = fread(q_table, sizeof(QEntry), Q_TABLE_SIZE, f);
    fclose(f);
    
    if (read == Q_TABLE_SIZE) {
        printf("✓ Q-table loaded from %s\n", filename);
        return q_table;
    } else {
        free(q_table);
        printf("Error loading Q-table!\n");
        return NULL;
    }
}

// Play interactive game
void play_interactive(QEntry* q_table) {
    if (!q_table) {
        printf("No trained AI available! Please train first.\n");
        return;
    }
    
    GameState game;
    for (int i = 0; i < BOARD_SIZE; i++) {
        game.board[i] = 0;
    }
    game.current_player = 1;
    game.winner = 0;
    
    printf("\n========================================\n");
    printf("   Tic Tac Toe: Human vs Trained AI\n");
    printf("========================================\n");
    printf("You are X, AI is O\n");
    print_board_positions();
    
    char moves[BOARD_SIZE];
    
    while (game.winner == 0) {
        print_board(game.board);
        
        if (game.current_player == 1) {
            // Human turn
            int num_moves = get_available_moves_host(game.board, moves);
            if (num_moves == 0) {
                game.winner = 2;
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
                    printf("Invalid input!\n");
                    while(getchar() != '\n');
                    continue;
                }
                
                position--;
                if (position < 0 || position >= BOARD_SIZE || game.board[position] != 0) {
                    printf("Invalid move! Try again.\n");
                    continue;
                }
                valid = 1;
            }
            
            game.board[position] = 1;
            
        } else {
            // AI turn
            printf("AI is thinking...\n");
            char ai_move = get_ai_move_trained(q_table, game.board, Q_TABLE_SIZE);
            if (ai_move == -1) {
                game.winner = 2;
                break;
            }
            
            game.board[ai_move] = -1;
            printf("AI plays position: %d\n", ai_move + 1);
        }
        
        if (check_winner_host(game.board, game.current_player)) {
            game.winner = game.current_player;
            break;
        }
        
        game.current_player = -game.current_player;
    }
    
    print_board(game.board);
    
    printf("========================================\n");
    if (game.winner == 1) {
        printf("🎉 YOU WIN! Congratulations!\n");
    } else if (game.winner == -1) {
        printf("🤖 AI WINS! The AI learned well!\n");
    } else {
        printf("🤝 It's a TIE! Good game!\n");
    }
    printf("========================================\n\n");
}


int main(int argc, char** argv) {
    printf("=== CUDA Q-Learning Tic Tac Toe ===\n\n");
    
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        printf("No CUDA device found!\n");
        return 1;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Using GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n\n", prop.major, prop.minor);
    
    QEntry* q_table = NULL;
    const char* q_table_file = "q_table.dat";
    
    // Try to load existing Q-table
    q_table = load_q_table(q_table_file);
    
    while (1) {
        printf("\n========================================\n");
        printf("   Main Menu\n");
        printf("========================================\n");
        printf("1. Train AI (50 episodes × 10k games)\n");
        printf("2. Train AI (Custom)\n");
        printf("3. Play against AI\n");
        printf("4. Save Q-table\n");
        printf("5. Load Q-table\n");
        printf("6. Exit\n");
        printf("========================================\n");
        printf("Choice: ");
        
        int choice;
        if (scanf("%d", &choice) != 1) {
            printf("Invalid input!\n");
            while(getchar() != '\n');
            continue;
        }
        
        switch (choice) {
            case 1:
                if (q_table) free(q_table);
                train_ai(&q_table, 50, 10000);
                save_q_table(q_table, q_table_file);
                break;
                
            case 2: {
                int episodes, games;
                printf("Number of episodes: ");
                scanf("%d", &episodes);
                printf("Games per episode: ");
                scanf("%d", &games);
                
                if (q_table) free(q_table);
                train_ai(&q_table, episodes, games);
                save_q_table(q_table, q_table_file);
                break;
            }
                
            case 3:
                play_interactive(q_table);
                break;
                
            case 4:
                if (q_table) {
                    save_q_table(q_table, q_table_file);
                } else {
                    printf("No Q-table to save!\n");
                }
                break;
                
            case 5:
                if (q_table) free(q_table);
                q_table = load_q_table(q_table_file);
                break;
                
            case 6:
                if (q_table) {
                    printf("Save Q-table before exit? (y/n): ");
                    char answer;
                    scanf(" %c", &answer);
                    if (answer == 'y' || answer == 'Y') {
                        save_q_table(q_table, q_table_file);
                    }
                    free(q_table);
                }
                printf("Goodbye!\n");
                return 0;
                
            default:
                printf("Invalid choice!\n");
        }
    }
    
    return 0;
}
