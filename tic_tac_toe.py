def print_board(board):
    """Print the current game board."""
    print("\n")
    print(f" {board[0]} | {board[1]} | {board[2]} ")
    print("---+---+---")
    print(f" {board[3]} | {board[4]} | {board[5]} ")
    print("---+---+---")
    print(f" {board[6]} | {board[7]} | {board[8]} ")
    print("\n")


def check_winner(board, player):
    """Check if the given player has won."""
    # All possible winning combinations
    winning_combinations = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
        [0, 4, 8], [2, 4, 6]              # Diagonals
    ]
    
    for combo in winning_combinations:
        if board[combo[0]] == board[combo[1]] == board[combo[2]] == player:
            return True
    return False


def check_tie(board):
    """Check if the game is a tie."""
    return all(space != " " for space in board)


def get_player_move(board, player):
    """Get a valid move from the player."""
    while True:
        try:
            move = input(f"Player {player}, enter your move (1-9): ")
            move = int(move) - 1  # Convert to 0-indexed
            
            if move < 0 or move > 8:
                print("Invalid input! Please enter a number between 1 and 9.")
                continue
            
            if board[move] != " ":
                print("That spot is already taken! Choose another.")
                continue
            
            return move
        except ValueError:
            print("Invalid input! Please enter a number between 1 and 9.")
        except KeyboardInterrupt:
            print("\n\nGame interrupted. Thanks for playing!")
            exit()


def play_game():
    """Main game loop."""
    # Initialize empty board
    board = [" " for _ in range(9)]
    current_player = "X"
    
    print("=" * 30)
    print("  Welcome to Tic Tac Toe!")
    print("=" * 30)
    print("\nBoard positions:")
    print(" 1 | 2 | 3 ")
    print("---+---+---")
    print(" 4 | 5 | 6 ")
    print("---+---+---")
    print(" 7 | 8 | 9 ")
    print()
    
    # Game loop
    while True:
        print_board(board)
        
        # Get player move
        move = get_player_move(board, current_player)
        board[move] = current_player
        
        # Check for winner
        if check_winner(board, current_player):
            print_board(board)
            print(f"🎉 Congratulations! Player {current_player} wins! 🎉")
            break
        
        # Check for tie
        if check_tie(board):
            print_board(board)
            print("It's a tie! Good game!")
            break
        
        # Switch players
        current_player = "O" if current_player == "X" else "X"
    
    # Ask to play again
    play_again = input("\nWould you like to play again? (yes/no): ").lower()
    if play_again in ["yes", "y"]:
        play_game()
    else:
        print("Thanks for playing! Goodbye!")


if __name__ == "__main__":
    play_game()
