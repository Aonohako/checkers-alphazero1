"""
AlphaZero Training Pipeline for Checkers
Self-play, training, and evaluation
"""
import os
import time
import random
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
from collections import deque
import threading
import json

from game_logic import CheckersGame
from checkers_env import CheckersEnv
from mcts import MCTS, RandomMCTS
from neural_network import CheckersNet, CheckersNetTrainer, create_model, load_model, TORCH_AVAILABLE


@dataclass
class GameData:
    """Data from a single game for training"""
    states: List[np.ndarray]
    policies: List[np.ndarray]
    values: List[float]
    
    def __len__(self):
        return len(self.states)


class ReplayBuffer:
    """Replay buffer for storing training data"""
    
    def __init__(self, max_size: int = 100000):
        self.buffer = deque(maxlen=max_size)
    
    def add(self, game_data: GameData):
        """Add data from a game to the buffer"""
        for state, policy, value in zip(game_data.states, 
                                         game_data.policies, 
                                         game_data.values):
            self.buffer.append((state, policy, value))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a batch of training data"""
        batch_size = min(batch_size, len(self.buffer))
        indices = random.sample(range(len(self.buffer)), batch_size)
        
        states = []
        policies = []
        values = []
        
        for i in indices:
            state, policy, value = self.buffer[i]
            states.append(state)
            policies.append(policy)
            values.append(value)
        
        return (
            np.array(states, dtype=np.float32),
            np.array(policies, dtype=np.float32),
            np.array(values, dtype=np.float32)
        )
    
    def __len__(self):
        return len(self.buffer)


class AlphaZeroTrainer:
    """
    AlphaZero Training Pipeline
    
    1. Self-play: Use MCTS with current model to play games
    2. Training: Update model on collected data
    3. Evaluation: Compare new model against previous
    """
    
    def __init__(self,
                 model: Optional[CheckersNet] = None,
                 num_simulations: int = 100,
                 c_puct: float = 1.5,
                 temperature: float = 1.0,
                 temperature_threshold: int = 30,
                 batch_size: int = 64,
                 buffer_size: int = 100000,
                 learning_rate: float = 0.001,
                 device: str = 'cpu',
                 model_dir: str = './models'):
        
        self.model = model or create_model(device)
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.temperature_threshold = temperature_threshold
        self.batch_size = batch_size
        self.device = device
        self.model_dir = model_dir
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Initialize components
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        if TORCH_AVAILABLE:
            self.trainer = CheckersNetTrainer(
                self.model,
                lr=learning_rate,
                device=device
            )
        else:
            self.trainer = CheckersNetTrainer(self.model)
        
        self.mcts = MCTS(
            model=self.model,
            num_simulations=num_simulations,
            c_puct=c_puct,
            temperature=temperature
        )
        
        # Training stats
        self.total_games = 0
        self.total_steps = 0
        self.training_history = []
        self.is_training = False
        self._stop_training = False
    
    def self_play_game(self) -> GameData:
        """
        Play a game using self-play with MCTS
        
        Returns:
            GameData containing states, policies, and values
        """
        env = CheckersEnv({'battle_mode': 'self_play_mode'})
        obs = env.reset()
        
        states = []
        policies = []
        players = []
        
        move_count = 0
        max_moves = 200  # Prevent infinite games
        
        while not env.game.game_over and move_count < max_moves:
            # Adjust temperature based on move count
            if move_count < self.temperature_threshold:
                self.mcts.temperature = self.temperature
            else:
                self.mcts.temperature = 0.1  # More deterministic later
            
            # Get action and policy from MCTS
            action, policy = self.mcts.search(env)
            
            # Store data
            states.append(env.game.get_state())
            policies.append(policy)
            players.append(env.current_player)
            
            # Execute action
            env.step(action)
            move_count += 1
        
        # Determine game result
        winner = env.game.winner
        
        # Assign values based on game result
        values = []
        for player in players:
            if winner is None:
                values.append(0.0)  # Draw
            elif winner == player:
                values.append(1.0)  # Win
            else:
                values.append(-1.0)  # Loss
        
        self.total_games += 1
        
        return GameData(states=states, policies=policies, values=values)
    
    def train_step(self) -> Dict[str, float]:
        """
        Perform one training step on sampled data
        
        Returns:
            Dictionary with loss values
        """
        if len(self.replay_buffer) < self.batch_size:
            return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}
        
        states, policies, values = self.replay_buffer.sample(self.batch_size)
        
        losses = self.trainer.train_step(states, policies, values)
        self.total_steps += 1
        
        return losses
    
    def train(self, 
              num_iterations: int = 100,
              games_per_iteration: int = 10,
              train_steps_per_iteration: int = 50,
              save_interval: int = 10,
              callback=None) -> List[Dict[str, Any]]:
        """
        Run the full training loop
        
        Args:
            num_iterations: Number of training iterations
            games_per_iteration: Self-play games per iteration
            train_steps_per_iteration: Training steps per iteration
            save_interval: Save model every N iterations
            callback: Optional callback function(iteration, stats)
            
        Returns:
            List of training statistics
        """
        self.is_training = True
        self._stop_training = False
        history = []
        
        for iteration in range(num_iterations):
            if self._stop_training:
                break
            
            start_time = time.time()
            
            # Self-play phase
            games_data = []
            for _ in range(games_per_iteration):
                if self._stop_training:
                    break
                game_data = self.self_play_game()
                games_data.append(game_data)
                self.replay_buffer.add(game_data)
            
            # Training phase
            losses = []
            for _ in range(train_steps_per_iteration):
                if self._stop_training:
                    break
                loss = self.train_step()
                losses.append(loss)
            
            # Compute average losses
            avg_loss = {
                'total_loss': np.mean([l['total_loss'] for l in losses]),
                'policy_loss': np.mean([l['policy_loss'] for l in losses]),
                'value_loss': np.mean([l['value_loss'] for l in losses])
            }
            
            # Compute game statistics
            total_moves = sum(len(gd) for gd in games_data)
            avg_game_length = total_moves / len(games_data) if games_data else 0
            
            elapsed = time.time() - start_time
            
            stats = {
                'iteration': iteration + 1,
                'total_games': self.total_games,
                'total_steps': self.total_steps,
                'buffer_size': len(self.replay_buffer),
                'avg_game_length': avg_game_length,
                'elapsed_time': elapsed,
                **avg_loss
            }
            
            history.append(stats)
            self.training_history.append(stats)
            
            # Save model
            if (iteration + 1) % save_interval == 0:
                self.save_model(f'model_iter_{iteration + 1}.pth')
            
            # Callback
            if callback:
                callback(iteration + 1, stats)
            
            print(f"Iteration {iteration + 1}/{num_iterations}: "
                  f"Loss={avg_loss['total_loss']:.4f}, "
                  f"Games={self.total_games}, "
                  f"Buffer={len(self.replay_buffer)}")
        
        self.is_training = False
        
        # Save final model
        self.save_model('model_final.pth')
        
        return history
    
    def stop_training(self):
        """Stop the training loop"""
        self._stop_training = True
    
    def save_model(self, filename: str):
        """Save the current model"""
        path = os.path.join(self.model_dir, filename)
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load_model(self, filename: str):
        """Load a model"""
        path = os.path.join(self.model_dir, filename)
        if os.path.exists(path):
            self.model.load(path)
            print(f"Model loaded from {path}")
            return True
        return False
    
    def evaluate_against_random(self, num_games: int = 20) -> float:
        """
        Evaluate current model against random player
        
        Returns:
            Win rate of the model
        """
        wins = 0
        
        for game_idx in range(num_games):
            env = CheckersEnv({'battle_mode': 'self_play_mode'})
            env.reset()
            
            # Alternate who plays first
            model_player = 1 if game_idx % 2 == 0 else 2
            
            while not env.game.game_over:
                if env.current_player == model_player:
                    # Model's turn
                    self.mcts.temperature = 0.1
                    action, _ = self.mcts.search(env)
                else:
                    # Random player's turn
                    legal_actions = env.legal_actions
                    action = np.random.choice(legal_actions) if legal_actions else 0
                
                env.step(action)
            
            if env.game.winner == model_player:
                wins += 1
        
        return wins / num_games
    
    def get_training_status(self) -> Dict[str, Any]:
        """Get current training status"""
        if not self.training_history:
            return {
                'is_training': self.is_training,
                'episodes': 0,
                'loss': None,
                'winrate': None,
                'progress': 0
            }
        
        latest = self.training_history[-1]
        return {
            'is_training': self.is_training,
            'episodes': latest.get('total_games', 0),
            'loss': latest.get('total_loss', None),
            'winrate': None,  # Would need to track this
            'progress': latest.get('iteration', 0)
        }


class AIPlayer:
    """AI Player wrapper for game playing"""
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 num_simulations: int = 100,
                 use_neural_network: bool = True):
        
        self.num_simulations = num_simulations
        
        if use_neural_network and model_path and os.path.exists(model_path):
            self.model = load_model(model_path)
            self.mcts = MCTS(
                model=self.model,
                num_simulations=num_simulations,
                temperature=0.1  # Deterministic play
            )
        else:
            # Use random MCTS
            self.model = None
            self.mcts = RandomMCTS(num_simulations=num_simulations)
    
    def get_action(self, env: CheckersEnv) -> int:
        """Get the best action for the current position"""
        action, _ = self.mcts.search(env)
        return action
    
    def get_move(self, board: List[List[int]], current_player: int) -> List[int]:
        """
        Get a move given a board state
        
        Args:
            board: 8x8 board as nested list
            current_player: Current player (1 or 2)
            
        Returns:
            [from_row, from_col, to_row, to_col]
        """
        env = CheckersEnv({'battle_mode': 'self_play_mode'})
        env.reset()
        env.game.board = np.array(board, dtype=np.int32)
        env.game.current_player = current_player
        
        action = self.get_action(env)
        
        moves = env.game.get_all_valid_moves()
        if action < len(moves):
            move = moves[action]
            return [move.from_row, move.from_col, move.to_row, move.to_col]
        
        return None


# Global trainer instance for API
_trainer: Optional[AlphaZeroTrainer] = None
_ai_player: Optional[AIPlayer] = None


def get_trainer() -> AlphaZeroTrainer:
    """Get or create the global trainer instance"""
    global _trainer
    if _trainer is None:
        _trainer = AlphaZeroTrainer(
            num_simulations=100,
            model_dir='./models'
        )
    return _trainer


def get_ai_player(num_simulations: int = 100) -> AIPlayer:
    """Get or create the global AI player instance"""
    global _ai_player
    if _ai_player is None or _ai_player.num_simulations != num_simulations:
        model_path = './models/model_final.pth'
        _ai_player = AIPlayer(
            model_path=model_path,
            num_simulations=num_simulations
        )
    return _ai_player


def self_play_game() -> Dict[str, Any]:
    """Run a single self-play game and return statistics"""
    trainer = get_trainer()
    game_data = trainer.self_play_game()
    
    return {
        'num_moves': len(game_data),
        'total_games': trainer.total_games
    }
