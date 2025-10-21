"""
Tic Tac Toe Q-Learning Agent
This implementation serves as the foundation before GPU acceleration with CUDA.
"""

import numpy as np
import pickle
from collections import defaultdict
import random


class TicTacToeEnv:
    """Tic Tac Toe environment for reinforcement learning."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset the game to initial state."""
        self.board = np.zeros(9, dtype=np.int8)  # 0 = empty, 1 = X, -1 = O
        self.current_player = 1  # X starts
        return self.get_state()
    
    def get_state(self):
        """Get current board state as a tuple (hashable for Q-table)."""
        return tuple(self.board)
    
    def get_available_actions(self):
        """Get list of available moves."""
        return [i for i in range(9) if self.board[i] == 0]
    
    def step(self, action):
        """
        Take an action and return (next_state, reward, done, info).
        """
        if self.board[action] != 0:
            # Invalid move
            return self.get_state(), -10, True, {"invalid": True}
        
        # Make the move
        self.board[action] = self.current_player
        
        # Check for win
        if self.check_winner(self.current_player):
            reward = 1 if self.current_player == 1 else -1
            return self.get_state(), reward, True, {"winner": self.current_player}
        
        # Check for tie
        if len(self.get_available_actions()) == 0:
            return self.get_state(), 0, True, {"tie": True}
        
        # Continue game
        self.current_player *= -1  # Switch player
        return self.get_state(), 0, False, {}
    
    def check_winner(self, player):
        """Check if the given player has won."""
        b = self.board.reshape(3, 3)
        
        # Check rows, columns, and diagonals
        for i in range(3):
            if np.all(b[i, :] == player) or np.all(b[:, i] == player):
                return True
        
        if b[0, 0] == b[1, 1] == b[2, 2] == player:
            return True
        if b[0, 2] == b[1, 1] == b[2, 0] == player:
            return True
        
        return False
    
    def render(self):
        """Print the board."""
        symbols = {0: " ", 1: "X", -1: "O"}
        b = self.board.reshape(3, 3)
        print("\n")
        for i in range(3):
            print(" " + " | ".join(symbols[b[i, j]] for j in range(3)))
            if i < 2:
                print("---+---+---")
        print("\n")


class QLearningAgent:
    """Q-Learning agent for Tic Tac Toe."""
    
    def __init__(self, player=1, learning_rate=0.1, discount_factor=0.95, 
                 epsilon=0.1, epsilon_decay=0.9995, min_epsilon=0.01):
        self.player = player
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Q-table: maps (state, action) -> Q-value
        self.q_table = defaultdict(float)
        
        # Training statistics
        self.wins = 0
        self.losses = 0
        self.ties = 0
    
    def get_q_value(self, state, action):
        """Get Q-value for a state-action pair."""
        return self.q_table[(state, action)]
    
    def get_action(self, state, available_actions, training=True):
        """
        Choose action using epsilon-greedy policy.
        """
        if training and random.random() < self.epsilon:
            # Explore: random action
            return random.choice(available_actions)
        else:
            # Exploit: best action
            q_values = [self.get_q_value(state, a) for a in available_actions]
            max_q = max(q_values)
            
            # If multiple actions have the same max Q-value, choose randomly
            best_actions = [a for a, q in zip(available_actions, q_values) if q == max_q]
            return random.choice(best_actions)
    
    def update_q_value(self, state, action, reward, next_state, next_available_actions, done):
        """
        Update Q-value using the Q-learning update rule:
        Q(s,a) = Q(s,a) + α * [r + γ * max(Q(s',a')) - Q(s,a)]
        """
        current_q = self.get_q_value(state, action)
        
        if done:
            # No future rewards
            target_q = reward
        else:
            # Max Q-value for next state
            next_q_values = [self.get_q_value(next_state, a) for a in next_available_actions]
            max_next_q = max(next_q_values) if next_q_values else 0
            target_q = reward + self.gamma * max_next_q
        
        # Update Q-value
        self.q_table[(state, action)] = current_q + self.lr * (target_q - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
    
    def save(self, filename):
        """Save the Q-table to a file."""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Model saved to {filename}")
    
    def load(self, filename):
        """Load the Q-table from a file."""
        with open(filename, 'rb') as f:
            self.q_table = defaultdict(float, pickle.load(f))
        print(f"Model loaded from {filename}")


def train_agents(episodes, print_every=5000):
    """
    Train two Q-learning agents by playing against each other.
    This is the function we'll parallelize with CUDA.
    """
    env = TicTacToeEnv()
    agent_x = QLearningAgent(player=1, epsilon=0.3)
    agent_o = QLearningAgent(player=-1, epsilon=0.3)
    
    print("Starting training...")
    print("=" * 60)
    
    for episode in range(episodes):
        state = env.reset()
        done = False
        
        # Store transitions for both agents
        transitions_x = []
        transitions_o = []
        
        while not done:
            current_agent = agent_x if env.current_player == 1 else agent_o
            available_actions = env.get_available_actions()
            
            # Agent chooses action
            action = current_agent.get_action(state, available_actions, training=True)
            
            # Take action
            next_state, reward, done, info = env.step(action)
            
            # Store transition
            if env.current_player == -1:  # X just moved (player switched)
                transitions_x.append((state, action, reward, next_state, done))
            else:  # O just moved
                transitions_o.append((state, action, reward, next_state, done))
            
            state = next_state
        
        # Update Q-values for agent X
        for i, (s, a, r, ns, d) in enumerate(transitions_x):
            # Adjust reward based on final outcome
            if d and "winner" in info:
                final_reward = 1 if info["winner"] == 1 else -1
            elif d and "tie" in info:
                final_reward = 0
            else:
                final_reward = r
            
            next_actions = [j for j in range(9) if ns[j] == 0]
            agent_x.update_q_value(s, a, final_reward, ns, next_actions, d)
        
        # Update Q-values for agent O
        for i, (s, a, r, ns, d) in enumerate(transitions_o):
            # Adjust reward (O's perspective)
            if d and "winner" in info:
                final_reward = 1 if info["winner"] == -1 else -1
            elif d and "tie" in info:
                final_reward = 0
            else:
                final_reward = r
            
            next_actions = [j for j in range(9) if ns[j] == 0]
            agent_o.update_q_value(s, a, final_reward, ns, next_actions, d)
        
        # Track statistics
        if done and "winner" in info:
            if info["winner"] == 1:
                agent_x.wins += 1
                agent_o.losses += 1
            else:
                agent_o.wins += 1
                agent_x.losses += 1
        elif done and "tie" in info:
            agent_x.ties += 1
            agent_o.ties += 1
        
        # Decay epsilon
        agent_x.decay_epsilon()
        agent_o.decay_epsilon()
        
        # Print progress
        if (episode + 1) % print_every == 0:
            print(f"\nEpisode {episode + 1}/{episodes}")
            print(f"Agent X - Wins: {agent_x.wins}, Losses: {agent_x.losses}, "
                  f"Ties: {agent_x.ties}, Epsilon: {agent_x.epsilon:.4f}")
            print(f"Agent O - Wins: {agent_o.wins}, Losses: {agent_o.losses}, "
                  f"Ties: {agent_o.ties}, Epsilon: {agent_o.epsilon:.4f}")
            print(f"Q-table size - X: {len(agent_x.q_table)}, O: {len(agent_o.q_table)}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    
    return agent_x, agent_o


def play_against_agent(agent, human_player='X'):
    """
    Play a game against the trained agent.
    """
    env = TicTacToeEnv()
    state = env.reset()
    done = False
    
    human_value = 1 if human_player == 'X' else -1
    agent.player = -human_value
    
    print("\n" + "=" * 40)
    print(f"  You are {human_player}, Agent is {'O' if human_player == 'X' else 'X'}")
    print("=" * 40)
    print("\nBoard positions:")
    print(" 1 | 2 | 3 ")
    print("---+---+---")
    print(" 4 | 5 | 6 ")
    print("---+---+---")
    print(" 7 | 8 | 9 ")
    
    while not done:
        env.render()
        
        if env.current_player == human_value:
            # Human's turn
            available = env.get_available_actions()
            while True:
                try:
                    move = int(input(f"Your move (1-9): ")) - 1
                    if move in available:
                        break
                    print("Invalid move! Choose an empty square.")
                except ValueError:
                    print("Please enter a number 1-9")
        else:
            # Agent's turn
            available = env.get_available_actions()
            move = agent.get_action(state, available, training=False)
            print(f"Agent chooses position {move + 1}")
        
        state, reward, done, info = env.step(move)
    
    env.render()
    
    if "winner" in info:
        winner = "You" if info["winner"] == human_value else "Agent"
        print(f"🎉 {winner} won!")
    else:
        print("It's a tie!")
        # Ask to play again
    play_again = input("\nWould you like to play again? (yes/no): ").lower()
   
    if play_again in ["yes", "y"]:
        play_against_agent(agent_x, human_player='O')
    else:
        print("Thanks for playing! Goodbye!")


if __name__ == "__main__":
    # Train the agents
    agent_x, agent_o = train_agents(episodes=100000, print_every=10000)
    
    # Save the trained agents
    agent_x.save("agent_x.pkl")
    agent_o.save("agent_o.pkl")
    
    # Play against the agent
    print("\n\nNow you can play against the trained agent!")
    play_against_agent(agent_x, human_player='O')
