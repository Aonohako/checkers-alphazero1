"""
Checkers Game Logic
Complete implementation of checkers rules
"""
import copy
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Move:
    """Represents a move in the game"""
    from_row: int
    from_col: int
    to_row: int
    to_col: int
    is_capture: bool = False
    captured_pieces: List[Tuple[int, int]] = None
    
    def __post_init__(self):
        if self.captured_pieces is None:
            self.captured_pieces = []
    
    def to_list(self) -> List[int]:
        return [self.from_row, self.from_col, self.to_row, self.to_col]
    
    def __repr__(self):
        return f"Move({self.from_row},{self.from_col} -> {self.to_row},{self.to_col})"


class CheckersGame:
    """
    Checkers Game Implementation
    
    Board representation:
    - 0: Empty
    - 1: Black piece
    - 2: White piece
    - 3: Black king
    - 4: White king
    
    Players:
    - 1: Black (starts at top, moves down)
    - 2: White (starts at bottom, moves up)
    """
    
    EMPTY = 0
    BLACK = 1
    WHITE = 2
    BLACK_KING = 3
    WHITE_KING = 4
    
    def __init__(self):
        self.board = self._create_initial_board()
        self.current_player = 1  # Black starts
        self.move_history = []
        self.winner = None
        self.game_over = False
    
    def _create_initial_board(self) -> np.ndarray:
        """Create the initial board setup"""
        board = np.zeros((8, 8), dtype=np.int32)
        
        # Place black pieces (top 3 rows)
        for row in range(3):
            for col in range(8):
                if (row + col) % 2 == 1:
                    board[row, col] = self.BLACK
        
        # Place white pieces (bottom 3 rows)
        for row in range(5, 8):
            for col in range(8):
                if (row + col) % 2 == 1:
                    board[row, col] = self.WHITE
        
        return board
    
    def reset(self):
        """Reset the game to initial state"""
        self.board = self._create_initial_board()
        self.current_player = 1
        self.move_history = []
        self.winner = None
        self.game_over = False
    
    def copy(self) -> 'CheckersGame':
        """Create a deep copy of the game"""
        new_game = CheckersGame.__new__(CheckersGame)
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.move_history = self.move_history.copy()
        new_game.winner = self.winner
        new_game.game_over = self.game_over
        return new_game
    
    def get_state(self) -> np.ndarray:
        """
        Get the current state as a tensor for neural network input
        
        Returns:
            6-channel 8x8 tensor:
            - Channel 0: Current player's regular pieces
            - Channel 1: Current player's kings
            - Channel 2: Opponent's regular pieces
            - Channel 3: Opponent's kings
            - Channel 4: Current player indicator (all 1s or 0s)
            - Channel 5: Valid move positions
        """
        state = np.zeros((6, 8, 8), dtype=np.float32)
        
        if self.current_player == 1:
            own_piece, own_king = self.BLACK, self.BLACK_KING
            opp_piece, opp_king = self.WHITE, self.WHITE_KING
        else:
            own_piece, own_king = self.WHITE, self.WHITE_KING
            opp_piece, opp_king = self.BLACK, self.BLACK_KING
        
        state[0] = (self.board == own_piece).astype(np.float32)
        state[1] = (self.board == own_king).astype(np.float32)
        state[2] = (self.board == opp_piece).astype(np.float32)
        state[3] = (self.board == opp_king).astype(np.float32)
        state[4] = np.full((8, 8), self.current_player - 1, dtype=np.float32)
        
        # Mark valid move destinations
        valid_moves = self.get_all_valid_moves()
        for move in valid_moves:
            state[5, move.to_row, move.to_col] = 1.0
        
        return state
    
    def is_player_piece(self, row: int, col: int, player: int) -> bool:
        """Check if the piece at (row, col) belongs to the player"""
        piece = self.board[row, col]
        if player == 1:
            return piece == self.BLACK or piece == self.BLACK_KING
        return piece == self.WHITE or piece == self.WHITE_KING
    
    def is_opponent_piece(self, row: int, col: int, player: int) -> bool:
        """Check if the piece at (row, col) belongs to the opponent"""
        return self.is_player_piece(row, col, 3 - player)
    
    def is_king(self, row: int, col: int) -> bool:
        """Check if the piece at (row, col) is a king"""
        return self.board[row, col] in [self.BLACK_KING, self.WHITE_KING]
    
    def is_valid_position(self, row: int, col: int) -> bool:
        """Check if the position is within the board"""
        return 0 <= row < 8 and 0 <= col < 8
    
    def get_piece_moves(self, row: int, col: int, 
                        must_capture: bool = False) -> List[Move]:
        """Get all valid moves for a piece at (row, col)"""
        piece = self.board[row, col]
        if piece == self.EMPTY:
            return []
        
        is_king = piece in [self.BLACK_KING, self.WHITE_KING]
        is_black = piece in [self.BLACK, self.BLACK_KING]
        player = 1 if is_black else 2
        
        # Determine movement directions
        if is_king:
            directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        elif is_black:
            directions = [(1, -1), (1, 1)]  # Black moves down
        else:
            directions = [(-1, -1), (-1, 1)]  # White moves up
        
        # Check for captures (always check all 4 directions for captures)
        capture_directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        captures = []
        
        for dr, dc in capture_directions:
            jump_row = row + dr * 2
            jump_col = col + dc * 2
            mid_row = row + dr
            mid_col = col + dc
            
            if (self.is_valid_position(jump_row, jump_col) and
                self.board[jump_row, jump_col] == self.EMPTY and
                self.is_opponent_piece(mid_row, mid_col, player)):
                captures.append(Move(
                    from_row=row, from_col=col,
                    to_row=jump_row, to_col=jump_col,
                    is_capture=True,
                    captured_pieces=[(mid_row, mid_col)]
                ))
        
        if captures or must_capture:
            return captures
        
        # Regular moves
        moves = []
        for dr, dc in directions:
            new_row = row + dr
            new_col = col + dc
            
            if (self.is_valid_position(new_row, new_col) and
                self.board[new_row, new_col] == self.EMPTY):
                moves.append(Move(
                    from_row=row, from_col=col,
                    to_row=new_row, to_col=new_col,
                    is_capture=False
                ))
        
        return moves
    
    def get_multi_jump_moves(self, row: int, col: int, 
                              captured: List[Tuple[int, int]] = None) -> List[Move]:
        """Get all possible multi-jump sequences starting from (row, col)"""
        if captured is None:
            captured = []
        
        piece = self.board[row, col]
        is_black = piece in [self.BLACK, self.BLACK_KING]
        player = 1 if is_black else 2
        
        # Check for additional captures
        directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        next_captures = []
        
        for dr, dc in directions:
            jump_row = row + dr * 2
            jump_col = col + dc * 2
            mid_row = row + dr
            mid_col = col + dc
            
            # Skip already captured pieces
            if (mid_row, mid_col) in captured:
                continue
            
            if (self.is_valid_position(jump_row, jump_col) and
                self.board[jump_row, jump_col] == self.EMPTY and
                self.is_opponent_piece(mid_row, mid_col, player)):
                
                # Try this capture
                new_captured = captured + [(mid_row, mid_col)]
                
                # Temporarily make the move
                original_piece = self.board[row, col]
                original_mid = self.board[mid_row, mid_col]
                
                self.board[row, col] = self.EMPTY
                self.board[jump_row, jump_col] = original_piece
                self.board[mid_row, mid_col] = self.EMPTY
                
                # Check for more captures
                further_captures = self.get_multi_jump_moves(
                    jump_row, jump_col, new_captured
                )
                
                # Restore board
                self.board[row, col] = original_piece
                self.board[jump_row, jump_col] = self.EMPTY
                self.board[mid_row, mid_col] = original_mid
                
                if further_captures:
                    next_captures.extend(further_captures)
                else:
                    next_captures.append(Move(
                        from_row=row, from_col=col,
                        to_row=jump_row, to_col=jump_col,
                        is_capture=True,
                        captured_pieces=new_captured
                    ))
        
        return next_captures
    
    def get_all_valid_moves(self) -> List[Move]:
        """Get all valid moves for the current player"""
        all_captures = []
        all_moves = []
        
        for row in range(8):
            for col in range(8):
                if self.is_player_piece(row, col, self.current_player):
                    captures = self.get_piece_moves(row, col, must_capture=True)
                    if captures:
                        # Get multi-jump sequences
                        for capture in captures:
                            multi_jumps = self.get_multi_jump_moves(row, col)
                            if multi_jumps:
                                all_captures.extend(multi_jumps)
                            else:
                                all_captures.append(capture)
                    else:
                        moves = self.get_piece_moves(row, col)
                        all_moves.extend(moves)
        
        # If captures are available, they are mandatory
        if all_captures:
            return all_captures
        return all_moves
    
    def make_move(self, move: Move) -> bool:
        """
        Execute a move on the board
        
        Returns:
            True if the move was successful
        """
        if self.game_over:
            return False
        
        piece = self.board[move.from_row, move.from_col]
        
        # Move the piece
        self.board[move.from_row, move.from_col] = self.EMPTY
        self.board[move.to_row, move.to_col] = piece
        
        # Remove captured pieces
        if move.is_capture:
            for cap_row, cap_col in move.captured_pieces:
                self.board[cap_row, cap_col] = self.EMPTY
        
        # Check for king promotion
        if piece == self.BLACK and move.to_row == 7:
            self.board[move.to_row, move.to_col] = self.BLACK_KING
        elif piece == self.WHITE and move.to_row == 0:
            self.board[move.to_row, move.to_col] = self.WHITE_KING
        
        # Record move
        self.move_history.append(move)
        
        # Check for game over
        self._check_game_over()
        
        if not self.game_over:
            # Switch player
            self.current_player = 3 - self.current_player
        
        return True
    
    def make_move_from_coords(self, from_row: int, from_col: int, 
                               to_row: int, to_col: int) -> bool:
        """Make a move using coordinates"""
        valid_moves = self.get_all_valid_moves()
        
        for move in valid_moves:
            if (move.from_row == from_row and move.from_col == from_col and
                move.to_row == to_row and move.to_col == to_col):
                return self.make_move(move)
        
        return False
    
    def _check_game_over(self):
        """Check if the game is over"""
        # Count pieces
        black_count = np.sum((self.board == self.BLACK) | (self.board == self.BLACK_KING))
        white_count = np.sum((self.board == self.WHITE) | (self.board == self.WHITE_KING))
        
        if black_count == 0:
            self.game_over = True
            self.winner = 2
            return
        
        if white_count == 0:
            self.game_over = True
            self.winner = 1
            return
        
        # Check if next player has valid moves
        next_player = 3 - self.current_player
        has_moves = False
        
        for row in range(8):
            for col in range(8):
                if self.is_player_piece(row, col, next_player):
                    moves = self.get_piece_moves(row, col)
                    captures = self.get_piece_moves(row, col, must_capture=True)
                    if moves or captures:
                        has_moves = True
                        break
            if has_moves:
                break
        
        if not has_moves:
            self.game_over = True
            self.winner = self.current_player
    
    def get_winner(self) -> Optional[int]:
        """Get the winner (1 for black, 2 for white, None if not over)"""
        return self.winner
    
    def get_piece_count(self) -> Tuple[int, int]:
        """Get the count of pieces for each player"""
        black = np.sum((self.board == self.BLACK) | (self.board == self.BLACK_KING))
        white = np.sum((self.board == self.WHITE) | (self.board == self.WHITE_KING))
        return int(black), int(white)
    
    def get_board_list(self) -> List[List[int]]:
        """Get the board as a nested list"""
        return self.board.tolist()
    
    def set_board(self, board: List[List[int]]):
        """Set the board from a nested list"""
        self.board = np.array(board, dtype=np.int32)
    
    def action_to_move(self, action: int) -> Optional[Move]:
        """
        Convert action index to Move
        
        Action space: 8 * 8 * 4 = 256
        - Position: row * 8 + col (0-63)
        - Direction: 0-3 (4 diagonal directions)
        """
        valid_moves = self.get_all_valid_moves()
        
        if action < len(valid_moves):
            return valid_moves[action]
        return None
    
    def move_to_action(self, move: Move) -> int:
        """Convert Move to action index"""
        valid_moves = self.get_all_valid_moves()
        for i, m in enumerate(valid_moves):
            if (m.from_row == move.from_row and m.from_col == move.from_col and
                m.to_row == move.to_row and m.to_col == move.to_col):
                return i
        return -1
    
    def get_action_mask(self) -> np.ndarray:
        """Get mask of valid actions"""
        valid_moves = self.get_all_valid_moves()
        # Use dynamic action space based on number of valid moves
        mask = np.zeros(max(len(valid_moves), 1), dtype=np.float32)
        for i in range(len(valid_moves)):
            mask[i] = 1.0
        return mask
    
    def __repr__(self):
        symbols = {0: '.', 1: 'b', 2: 'w', 3: 'B', 4: 'W'}
        lines = []
        lines.append('  0 1 2 3 4 5 6 7')
        for row in range(8):
            line = f'{row} '
            for col in range(8):
                line += symbols[self.board[row, col]] + ' '
            lines.append(line)
        return '\n'.join(lines)
