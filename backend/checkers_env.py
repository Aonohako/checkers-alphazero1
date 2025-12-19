"""
Checkers Environment for AlphaZero
LightZero-style environment wrapper
"""
import copy
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass

from game_logic import CheckersGame, Move


@dataclass
class EnvTimestep:
    """Environment timestep data"""
    obs: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]


class CheckersEnv:
    """
    LightZero-style Checkers Environment
    
    Follows the pattern of LightZero's TicTacToeEnv with:
    - self_play_mode: For training
    - play_with_bot_mode: For evaluation against bot
    - eval_mode: For human evaluation
    """
    
    config = dict(
        env_id="Checkers",
        battle_mode='self_play_mode',
        bot_action_type='random',
        prob_random_action=0.0,
        channel_last=False,
        scale=True,
    )
    
    def __init__(self, cfg: dict = None):
        self._cfg = {**self.config, **(cfg or {})}
        self.battle_mode = self._cfg['battle_mode']
        self.bot_action_type = self._cfg['bot_action_type']
        self.prob_random_action = self._cfg['prob_random_action']
        self.channel_last = self._cfg['channel_last']
        self.scale = self._cfg['scale']
        
        self.game = CheckersGame()
        self.board_size = 8
        self.players = [1, 2]
        self._current_player = 1
    
    @property
    def observation_space(self) -> Dict[str, Any]:
        return {
            'shape': (6, 8, 8) if not self.channel_last else (8, 8, 6),
            'dtype': np.float32
        }
    
    @property
    def action_space(self) -> Dict[str, Any]:
        return {
            'type': 'discrete',
            'n': 256  # Max possible actions (will be masked)
        }
    
    @property
    def current_player(self) -> int:
        return self.game.current_player
    
    @property
    def current_player_index(self) -> int:
        return 0 if self.game.current_player == 1 else 1
    
    @property
    def legal_actions(self) -> List[int]:
        """Get list of legal action indices"""
        moves = self.game.get_all_valid_moves()
        return list(range(len(moves)))
    
    def reset(self, start_player_index: int = 0, 
              init_state: np.ndarray = None) -> Dict[str, Any]:
        """
        Reset the environment
        
        Args:
            start_player_index: 0 for black, 1 for white
            init_state: Optional initial board state
            
        Returns:
            Initial observation dictionary
        """
        self.game.reset()
        
        if start_player_index == 1:
            self.game.current_player = 2
        
        if init_state is not None:
            self.game.set_board(init_state.tolist())
        
        self._current_player = self.game.current_player
        
        return self._get_obs()
    
    def step(self, action: int) -> EnvTimestep:
        """
        Execute an action in the environment
        
        Args:
            action: Action index
            
        Returns:
            EnvTimestep with obs, reward, done, info
        """
        if self.battle_mode == 'self_play_mode':
            return self._step_self_play(action)
        elif self.battle_mode == 'play_with_bot_mode':
            return self._step_play_with_bot(action)
        else:
            return self._step_self_play(action)
    
    def _step_self_play(self, action: int) -> EnvTimestep:
        """Execute action in self-play mode"""
        # Apply random action with probability
        if np.random.rand() < self.prob_random_action:
            legal = self.legal_actions
            if legal:
                action = np.random.choice(legal)
        
        # Execute the move
        timestep = self._execute_action(action)
        
        if timestep.done:
            # Calculate reward from perspective of player who just moved
            if self.game.winner == self._current_player:
                timestep.info['eval_episode_return'] = 1.0
            elif self.game.winner is not None:
                timestep.info['eval_episode_return'] = -1.0
            else:
                timestep.info['eval_episode_return'] = 0.0
        
        return timestep
    
    def _step_play_with_bot(self, action: int) -> EnvTimestep:
        """Execute action in play-with-bot mode"""
        # Player 1's turn
        timestep = self._execute_action(action)
        
        if timestep.done:
            timestep.obs['to_play'] = -1
            return timestep
        
        # Bot's turn (Player 2)
        bot_action = self._get_bot_action()
        timestep = self._execute_action(bot_action)
        
        # Flip reward for bot's move (from player 1's perspective)
        timestep = EnvTimestep(
            obs=timestep.obs,
            reward=-timestep.reward,
            done=timestep.done,
            info=timestep.info
        )
        timestep.info['eval_episode_return'] = -timestep.reward
        timestep.obs['to_play'] = -1
        
        return timestep
    
    def _execute_action(self, action: int) -> EnvTimestep:
        """Execute a single action"""
        moves = self.game.get_all_valid_moves()
        
        if action < 0 or action >= len(moves):
            # Invalid action - choose random valid action
            if moves:
                action = np.random.randint(len(moves))
            else:
                return EnvTimestep(
                    obs=self._get_obs(),
                    reward=0.0,
                    done=True,
                    info={'error': 'No valid moves'}
                )
        
        move = moves[action]
        current_player = self.game.current_player
        self.game.make_move(move)
        
        # Calculate reward
        reward = 0.0
        done = self.game.game_over
        
        if done:
            if self.game.winner == current_player:
                reward = 1.0
            elif self.game.winner is not None:
                reward = -1.0
        
        self._current_player = current_player
        
        return EnvTimestep(
            obs=self._get_obs(),
            reward=reward,
            done=done,
            info={'winner': self.game.winner}
        )
    
    def _get_obs(self) -> Dict[str, Any]:
        """Get the current observation"""
        state = self.game.get_state()
        
        if self.scale:
            state = state / 2.0
        
        if self.channel_last:
            state = np.transpose(state, (1, 2, 0))
        
        action_mask = np.zeros(256, dtype=np.int8)
        legal = self.legal_actions
        for a in legal:
            action_mask[a] = 1
        
        obs = {
            'observation': state,
            'action_mask': action_mask,
            'board': self.game.board.copy(),
            'current_player_index': self.current_player_index,
            'to_play': self.game.current_player
        }
        
        return obs
    
    def _get_bot_action(self) -> int:
        """Get action from bot"""
        if self.bot_action_type == 'random':
            return self.random_action()
        else:
            return self.random_action()
    
    def random_action(self) -> int:
        """Get a random valid action"""
        legal = self.legal_actions
        if legal:
            return np.random.choice(legal)
        return 0
    
    def get_done_winner(self) -> Tuple[bool, int]:
        """
        Get game status
        
        Returns:
            (done, winner): done=True if game over
                           winner=1 for black, 2 for white, -1 for draw/ongoing
        """
        if self.game.game_over:
            return True, self.game.winner if self.game.winner else -1
        return False, -1
    
    def get_done_reward(self) -> Tuple[bool, Optional[float]]:
        """
        Get done status and reward from player 1's perspective
        
        Returns:
            (done, reward): reward is 1 for win, -1 for loss, 0 for draw
        """
        done, winner = self.get_done_winner()
        if not done:
            return False, None
        
        if winner == 1:
            return True, 1.0
        elif winner == 2:
            return True, -1.0
        else:
            return True, 0.0
    
    def simulate_action(self, action: int) -> 'CheckersEnv':
        """
        Simulate an action and return the new environment state
        Used in MCTS for AlphaZero
        """
        new_env = self.copy()
        new_env.step(action)
        return new_env
    
    def copy(self) -> 'CheckersEnv':
        """Create a deep copy of the environment"""
        new_env = CheckersEnv.__new__(CheckersEnv)
        new_env._cfg = self._cfg.copy()
        new_env.battle_mode = self.battle_mode
        new_env.bot_action_type = self.bot_action_type
        new_env.prob_random_action = self.prob_random_action
        new_env.channel_last = self.channel_last
        new_env.scale = self.scale
        new_env.game = self.game.copy()
        new_env.board_size = self.board_size
        new_env.players = self.players.copy()
        new_env._current_player = self._current_player
        return new_env
    
    def render(self, mode: str = 'human'):
        """Render the current game state"""
        if mode == 'human':
            print(self.game)
        elif mode == 'rgb_array':
            # Return a simple RGB representation
            img = np.zeros((8, 8, 3), dtype=np.uint8)
            for row in range(8):
                for col in range(8):
                    if (row + col) % 2 == 0:
                        img[row, col] = [200, 200, 180]  # Light square
                    else:
                        img[row, col] = [50, 80, 60]  # Dark square
                    
                    piece = self.game.board[row, col]
                    if piece == 1:
                        img[row, col] = [30, 30, 50]  # Black
                    elif piece == 2:
                        img[row, col] = [240, 240, 230]  # White
                    elif piece == 3:
                        img[row, col] = [50, 50, 80]  # Black king
                    elif piece == 4:
                        img[row, col] = [255, 215, 0]  # White king (gold)
            return img
    
    def seed(self, seed: int):
        """Set random seed"""
        np.random.seed(seed)
    
    def close(self):
        """Close the environment"""
        pass


def create_checkers_env(cfg: dict = None) -> CheckersEnv:
    """Factory function to create CheckersEnv"""
    return CheckersEnv(cfg)
