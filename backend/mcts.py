"""
Monte Carlo Tree Search (MCTS) Implementation
AlphaZero-style MCTS with neural network guidance
"""
import math
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import copy


@dataclass
class MCTSNode:
    """
    MCTS Node representing a game state
    
    Attributes:
        prior: Prior probability from policy network
        visit_count: Number of times this node has been visited
        value_sum: Sum of values from all visits
        children: Dictionary mapping actions to child nodes
        parent: Parent node
        action: Action that led to this node
    """
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    children: Dict[int, 'MCTSNode'] = field(default_factory=dict)
    parent: Optional['MCTSNode'] = None
    action: int = -1
    is_expanded: bool = False
    
    @property
    def value(self) -> float:
        """Get the mean value of this node"""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def ucb_score(self, parent_visit_count: int, c_puct: float = 1.5) -> float:
        """
        Calculate UCB score for node selection
        
        UCB = Q + c_puct * P * sqrt(N_parent) / (1 + N)
        
        Args:
            parent_visit_count: Visit count of parent node
            c_puct: Exploration constant
            
        Returns:
            UCB score
        """
        prior_score = c_puct * self.prior * math.sqrt(parent_visit_count) / (1 + self.visit_count)
        
        if self.visit_count > 0:
            # Value from the perspective of the player who made the move
            value_score = -self.value  # Negamax
        else:
            value_score = 0
        
        return value_score + prior_score
    
    def select_child(self, c_puct: float = 1.5) -> Tuple[int, 'MCTSNode']:
        """Select the child with highest UCB score"""
        best_score = -float('inf')
        best_action = -1
        best_child = None
        
        for action, child in self.children.items():
            score = child.ucb_score(self.visit_count, c_puct)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        
        return best_action, best_child
    
    def expand(self, policy: np.ndarray, legal_actions: List[int]):
        """
        Expand the node with children for each legal action
        
        Args:
            policy: Policy probabilities from neural network
            legal_actions: List of legal action indices
        """
        self.is_expanded = True
        
        # Mask illegal actions and renormalize
        masked_policy = np.zeros_like(policy)
        for action in legal_actions:
            if action < len(policy):
                masked_policy[action] = policy[action]
        
        policy_sum = masked_policy.sum()
        if policy_sum > 0:
            masked_policy /= policy_sum
        else:
            # Uniform distribution if policy is zero
            for action in legal_actions:
                if action < len(masked_policy):
                    masked_policy[action] = 1.0 / len(legal_actions)
        
        for action in legal_actions:
            if action < len(masked_policy):
                self.children[action] = MCTSNode(
                    prior=masked_policy[action],
                    parent=self,
                    action=action
                )
    
    def backup(self, value: float):
        """
        Backpropagate the value up the tree
        
        Args:
            value: Value to backup
        """
        node = self
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            value = -value  # Flip value for opponent
            node = node.parent


class MCTS:
    """
    Monte Carlo Tree Search for AlphaZero
    
    Performs MCTS guided by a neural network that provides:
    - Policy: Prior probabilities for actions
    - Value: Estimated value of the current state
    """
    
    def __init__(self, 
                 model=None,
                 num_simulations: int = 100,
                 c_puct: float = 1.5,
                 temperature: float = 1.0,
                 add_noise: bool = True,
                 noise_alpha: float = 0.3,
                 noise_weight: float = 0.25):
        """
        Initialize MCTS
        
        Args:
            model: Neural network model (CheckersNet)
            num_simulations: Number of MCTS simulations per move
            c_puct: Exploration constant
            temperature: Temperature for action selection
            add_noise: Whether to add Dirichlet noise at root
            noise_alpha: Dirichlet noise alpha parameter
            noise_weight: Weight of noise in prior
        """
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.add_noise = add_noise
        self.noise_alpha = noise_alpha
        self.noise_weight = noise_weight
    
    def search(self, env, return_policy: bool = True) -> Tuple[int, np.ndarray]:
        """
        Perform MCTS search from the current state
        
        Args:
            env: Game environment
            return_policy: Whether to return the policy
            
        Returns:
            (action, policy): Selected action and policy probabilities
        """
        root = MCTSNode()
        
        # Get initial policy and value from network
        policy, value = self._evaluate(env)
        legal_actions = env.legal_actions
        
        # Expand root node
        root.expand(policy, legal_actions)
        
        # Add Dirichlet noise to root for exploration
        if self.add_noise and len(legal_actions) > 0:
            self._add_noise_to_root(root, legal_actions)
        
        # Run simulations
        for _ in range(self.num_simulations):
            node = root
            sim_env = env.copy()
            search_path = [node]
            
            # Selection: traverse tree until we find an unexpanded node
            while node.is_expanded and len(node.children) > 0:
                action, node = node.select_child(self.c_puct)
                sim_env.step(action)
                search_path.append(node)
            
            # Check if game is over
            done, winner = sim_env.get_done_winner()
            
            if done:
                # Terminal node - use actual game result
                if winner == -1:
                    value = 0.0
                elif winner == sim_env.current_player:
                    value = 1.0
                else:
                    value = -1.0
            else:
                # Expansion: expand node if not terminal
                policy, value = self._evaluate(sim_env)
                legal_actions = sim_env.legal_actions
                
                if len(legal_actions) > 0:
                    node.expand(policy, legal_actions)
            
            # Backup
            node.backup(value)
        
        # Get action probabilities from visit counts
        action_probs = self._get_action_probs(root, legal_actions)
        
        # Select action based on temperature
        if self.temperature == 0:
            # Greedy selection
            action = max(root.children.keys(), 
                        key=lambda a: root.children[a].visit_count)
        else:
            # Sample based on visit counts
            actions = list(action_probs.keys())
            probs = np.array([action_probs[a] for a in actions])
            
            if self.temperature != 1.0:
                probs = probs ** (1.0 / self.temperature)
                probs /= probs.sum()
            
            action = np.random.choice(actions, p=probs)
        
        if return_policy:
            # Create full policy vector
            policy_vec = np.zeros(256, dtype=np.float32)
            for a, p in action_probs.items():
                policy_vec[a] = p
            return action, policy_vec
        
        return action, None
    
    def _evaluate(self, env) -> Tuple[np.ndarray, float]:
        """
        Evaluate position using neural network
        
        Args:
            env: Game environment
            
        Returns:
            (policy, value): Policy probabilities and state value
        """
        if self.model is None:
            # Return uniform policy if no model
            legal_actions = env.legal_actions
            policy = np.zeros(256, dtype=np.float32)
            if legal_actions:
                for action in legal_actions:
                    policy[action] = 1.0 / len(legal_actions)
            return policy, 0.0
        
        # Get state observation
        obs = env._get_obs()
        state = obs['observation']
        
        # Add batch dimension
        state_tensor = np.expand_dims(state, axis=0)
        
        # Get prediction from model
        policy, value = self.model.predict(state_tensor)
        
        return policy[0], value[0]
    
    def _add_noise_to_root(self, root: MCTSNode, legal_actions: List[int]):
        """Add Dirichlet noise to root node for exploration"""
        noise = np.random.dirichlet([self.noise_alpha] * len(legal_actions))
        
        for i, action in enumerate(legal_actions):
            if action in root.children:
                child = root.children[action]
                child.prior = (1 - self.noise_weight) * child.prior + \
                              self.noise_weight * noise[i]
    
    def _get_action_probs(self, root: MCTSNode, 
                          legal_actions: List[int]) -> Dict[int, float]:
        """Get action probabilities from visit counts"""
        action_probs = {}
        total_visits = sum(child.visit_count for child in root.children.values())
        
        if total_visits == 0:
            # Uniform if no visits
            for action in legal_actions:
                action_probs[action] = 1.0 / len(legal_actions)
        else:
            for action, child in root.children.items():
                action_probs[action] = child.visit_count / total_visits
        
        return action_probs
    
    def get_best_action(self, env) -> int:
        """Get the best action without returning policy"""
        action, _ = self.search(env, return_policy=False)
        return action


class RandomMCTS(MCTS):
    """MCTS with random rollouts instead of neural network"""
    
    def __init__(self, 
                 num_simulations: int = 100,
                 c_puct: float = 1.5,
                 rollout_depth: int = 50):
        super().__init__(
            model=None,
            num_simulations=num_simulations,
            c_puct=c_puct,
            add_noise=False
        )
        self.rollout_depth = rollout_depth
    
    def _evaluate(self, env) -> Tuple[np.ndarray, float]:
        """Evaluate using random rollout"""
        legal_actions = env.legal_actions
        
        # Uniform policy
        policy = np.zeros(256, dtype=np.float32)
        if legal_actions:
            for action in legal_actions:
                policy[action] = 1.0 / len(legal_actions)
        
        # Random rollout for value
        value = self._rollout(env)
        
        return policy, value
    
    def _rollout(self, env) -> float:
        """Perform a random rollout from current position"""
        sim_env = env.copy()
        current_player = sim_env.current_player
        
        for _ in range(self.rollout_depth):
            done, winner = sim_env.get_done_winner()
            if done:
                if winner == -1:
                    return 0.0
                elif winner == current_player:
                    return 1.0
                else:
                    return -1.0
            
            # Random action
            legal_actions = sim_env.legal_actions
            if not legal_actions:
                break
            
            action = np.random.choice(legal_actions)
            sim_env.step(action)
        
        # Game didn't end - estimate value based on piece difference
        black, white = sim_env.game.get_piece_count()
        if current_player == 1:
            return np.tanh((black - white) / 12.0)
        else:
            return np.tanh((white - black) / 12.0)
