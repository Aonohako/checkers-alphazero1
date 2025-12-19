"""
FastAPI Backend for Checkers with AlphaZero
REST API for game play and AI training
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import numpy as np
import threading
import uvicorn

from game_logic import CheckersGame, Move
from checkers_env import CheckersEnv
from alphazero import get_trainer, get_ai_player, AlphaZeroTrainer


# ===== Pydantic Models =====

class BoardState(BaseModel):
    board: List[List[int]]
    current_player: int = 1


class MoveRequest(BaseModel):
    board: List[List[int]]
    from_position: List[int]
    to_position: List[int]
    current_player: int = 1


class ValidMovesRequest(BaseModel):
    board: List[List[int]]
    position: List[int]
    current_player: int = 1


class AIMoveRequest(BaseModel):
    board: List[List[int]]
    current_player: int = 1
    mcts_simulations: int = 100


class NewGameRequest(BaseModel):
    mode: str = 'human-vs-ai'


class TrainingRequest(BaseModel):
    num_episodes: int = 100
    mcts_simulations: int = 100


class ValidMove(BaseModel):
    row: int
    col: int
    isCapture: bool = False


# ===== FastAPI App =====

app = FastAPI(
    title="Checkers AlphaZero API",
    description="REST API for Checkers game with AlphaZero AI",
    version="1.0.0"
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global game state
current_game = CheckersGame()
training_thread: Optional[threading.Thread] = None


# ===== API Endpoints =====

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Checkers AlphaZero API is running"}


@app.post("/api/game/new")
async def new_game(request: NewGameRequest):
    """Start a new game"""
    global current_game
    current_game = CheckersGame()
    
    return {
        "success": True,
        "board": current_game.get_board_list(),
        "current_player": current_game.current_player,
        "mode": request.mode
    }


@app.post("/api/game/move")
async def make_move(request: MoveRequest):
    """Execute a move on the board"""
    game = CheckersGame()
    game.set_board(request.board)
    game.current_player = request.current_player
    
    from_row, from_col = request.from_position
    to_row, to_col = request.to_position
    
    success = game.make_move_from_coords(from_row, from_col, to_row, to_col)
    
    if not success:
        raise HTTPException(status_code=400, detail="Invalid move")
    
    return {
        "success": True,
        "board": game.get_board_list(),
        "current_player": game.current_player,
        "game_over": game.game_over,
        "winner": game.winner
    }


@app.post("/api/game/valid-moves")
async def get_valid_moves(request: ValidMovesRequest):
    """Get valid moves for a piece at a position"""
    game = CheckersGame()
    game.set_board(request.board)
    game.current_player = request.current_player
    
    row, col = request.position
    
    # Check if this is the current player's piece
    if not game.is_player_piece(row, col, request.current_player):
        return {"valid_moves": []}
    
    # Get all valid moves for this player
    all_moves = game.get_all_valid_moves()
    
    # Filter moves from the selected position
    valid_moves = []
    for move in all_moves:
        if move.from_row == row and move.from_col == col:
            valid_moves.append({
                "row": move.to_row,
                "col": move.to_col,
                "isCapture": move.is_capture
            })
    
    return {"valid_moves": valid_moves}


@app.get("/api/game/valid-moves/{row}/{col}")
async def get_valid_moves_path(row: int, col: int, current_player: int = 1):
    """Get valid moves for a piece (alternative endpoint)"""
    global current_game
    
    if not current_game.is_player_piece(row, col, current_player):
        return {"valid_moves": []}
    
    all_moves = current_game.get_all_valid_moves()
    
    valid_moves = []
    for move in all_moves:
        if move.from_row == row and move.from_col == col:
            valid_moves.append({
                "row": move.to_row,
                "col": move.to_col,
                "isCapture": move.is_capture
            })
    
    return {"valid_moves": valid_moves}


@app.post("/api/game/ai-move")
async def get_ai_move(request: AIMoveRequest):
    """Get AI move using MCTS"""
    try:
        ai_player = get_ai_player(request.mcts_simulations)
        
        move = ai_player.get_move(
            request.board,
            request.current_player
        )
        
        if move is None:
            # No valid moves - game might be over
            game = CheckersGame()
            game.set_board(request.board)
            game.current_player = request.current_player
            
            return {
                "move": None,
                "game_over": game.game_over,
                "winner": game.winner
            }
        
        return {
            "move": move,
            "game_over": False,
            "winner": None
        }
    
    except Exception as e:
        # Fallback to random move
        game = CheckersGame()
        game.set_board(request.board)
        game.current_player = request.current_player
        
        moves = game.get_all_valid_moves()
        if moves:
            move = moves[np.random.randint(len(moves))]
            return {
                "move": [move.from_row, move.from_col, move.to_row, move.to_col],
                "game_over": False,
                "winner": None
            }
        
        return {
            "move": None,
            "game_over": True,
            "winner": 3 - request.current_player
        }


@app.get("/api/game/state")
async def get_game_state():
    """Get current game state"""
    global current_game
    
    black_count, white_count = current_game.get_piece_count()
    
    return {
        "board": current_game.get_board_list(),
        "current_player": current_game.current_player,
        "game_over": current_game.game_over,
        "winner": current_game.winner,
        "black_count": black_count,
        "white_count": white_count
    }


# ===== Training Endpoints =====

def run_training(num_episodes: int, mcts_simulations: int):
    """Background training function"""
    trainer = get_trainer()
    trainer.num_simulations = mcts_simulations
    trainer.mcts.num_simulations = mcts_simulations
    
    trainer.train(
        num_iterations=num_episodes,
        games_per_iteration=1,
        train_steps_per_iteration=10
    )


@app.post("/api/training/start")
async def start_training(request: TrainingRequest, background_tasks: BackgroundTasks):
    """Start AI training in background"""
    global training_thread
    
    trainer = get_trainer()
    
    if trainer.is_training:
        return {"success": False, "message": "Training already in progress"}
    
    # Run training in background
    background_tasks.add_task(
        run_training,
        request.num_episodes,
        request.mcts_simulations
    )
    
    return {
        "success": True,
        "message": f"Training started with {request.num_episodes} episodes"
    }


@app.post("/api/training/stop")
async def stop_training():
    """Stop the current training"""
    trainer = get_trainer()
    trainer.stop_training()
    
    return {"success": True, "message": "Training stopped"}


@app.get("/api/training/status")
async def get_training_status():
    """Get current training status"""
    trainer = get_trainer()
    status = trainer.get_training_status()
    
    return status


# ===== Main =====

def main():
    """Run the FastAPI server"""
    print("Starting Checkers AlphaZero API server...")
    print("API documentation: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
