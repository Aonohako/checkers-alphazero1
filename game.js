/**
 * Checkers Game - Frontend JavaScript
 * Handles game board rendering, user interactions, and API communication
 */

// ===== Configuration =====
const API_BASE_URL = 'http://localhost:8000/api';

// ===== Game State =====
class GameState {
    constructor() {
        this.board = this.createInitialBoard();
        this.currentPlayer = 1; // 1 = Black, 2 = White
        this.selectedPiece = null;
        this.validMoves = [];
        this.gameMode = 'human-vs-ai';
        this.gameOver = false;
        this.winner = null;
        this.moveHistory = [];
        this.blackCount = 12;
        this.whiteCount = 12;
        this.isAIThinking = false;
        this.mctsSimulations = 100;
    }

    createInitialBoard() {
        // 0 = empty, 1 = black, 2 = white, 3 = black king, 4 = white king
        const board = Array(8).fill(null).map(() => Array(8).fill(0));
        
        // Place black pieces (top 3 rows)
        for (let row = 0; row < 3; row++) {
            for (let col = 0; col < 8; col++) {
                if ((row + col) % 2 === 1) {
                    board[row][col] = 1;
                }
            }
        }
        
        // Place white pieces (bottom 3 rows)
        for (let row = 5; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                if ((row + col) % 2 === 1) {
                    board[row][col] = 2;
                }
            }
        }
        
        return board;
    }

    reset() {
        this.board = this.createInitialBoard();
        this.currentPlayer = 1;
        this.selectedPiece = null;
        this.validMoves = [];
        this.gameOver = false;
        this.winner = null;
        this.moveHistory = [];
        this.blackCount = 12;
        this.whiteCount = 12;
        this.isAIThinking = false;
    }

    getPieceAt(row, col) {
        return this.board[row][col];
    }

    isPlayerPiece(row, col, player) {
        const piece = this.board[row][col];
        if (player === 1) return piece === 1 || piece === 3;
        if (player === 2) return piece === 2 || piece === 4;
        return false;
    }

    isKing(row, col) {
        const piece = this.board[row][col];
        return piece === 3 || piece === 4;
    }
}

// ===== Game Controller =====
class CheckersGame {
    constructor() {
        this.state = new GameState();
        this.boardElement = document.getElementById('game-board');
        this.isConnected = false;
        
        this.initializeBoard();
        this.setupEventListeners();
        this.checkServerConnection();
    }

    initializeBoard() {
        this.boardElement.innerHTML = '';
        
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const square = document.createElement('div');
                square.className = `square ${(row + col) % 2 === 0 ? 'light' : 'dark'}`;
                square.dataset.row = row;
                square.dataset.col = col;
                
                this.boardElement.appendChild(square);
            }
        }
        
        this.renderPieces();
    }

    renderPieces() {
        // Clear all pieces first
        document.querySelectorAll('.piece').forEach(p => p.remove());
        
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const piece = this.state.board[row][col];
                if (piece !== 0) {
                    const pieceElement = this.createPieceElement(piece, row, col);
                    const square = this.getSquareElement(row, col);
                    square.appendChild(pieceElement);
                }
            }
        }
        
        this.updateGameInfo();
    }

    createPieceElement(piece, row, col) {
        const pieceElement = document.createElement('div');
        pieceElement.className = 'piece';
        
        if (piece === 1 || piece === 3) {
            pieceElement.classList.add('black');
        } else {
            pieceElement.classList.add('white');
        }
        
        if (piece === 3 || piece === 4) {
            pieceElement.classList.add('king');
        }
        
        pieceElement.dataset.row = row;
        pieceElement.dataset.col = col;
        
        return pieceElement;
    }

    getSquareElement(row, col) {
        return this.boardElement.querySelector(`[data-row="${row}"][data-col="${col}"]`);
    }

    setupEventListeners() {
        // Board click handler
        this.boardElement.addEventListener('click', (e) => this.handleBoardClick(e));
        
        // Mode buttons
        document.querySelectorAll('.mode-btn').forEach(btn => {
            btn.addEventListener('click', (e) => this.handleModeChange(e));
        });
        
        // Control buttons
        document.getElementById('new-game-btn').addEventListener('click', () => this.newGame());
        document.getElementById('play-again-btn').addEventListener('click', () => this.newGame());
        document.getElementById('undo-btn').addEventListener('click', () => this.undoMove());
        
        // AI settings
        const mctsSlider = document.getElementById('mcts-sims');
        mctsSlider.addEventListener('input', (e) => {
            this.state.mctsSimulations = parseInt(e.target.value);
            document.getElementById('mcts-sims-value').textContent = e.target.value;
        });
        
        // Training buttons
        document.getElementById('start-training-btn').addEventListener('click', () => this.startTraining());
        document.getElementById('stop-training-btn').addEventListener('click', () => this.stopTraining());
    }

    handleBoardClick(e) {
        if (this.state.gameOver || this.state.isAIThinking) return;
        
        const square = e.target.closest('.square');
        if (!square) return;
        
        const row = parseInt(square.dataset.row);
        const col = parseInt(square.dataset.col);
        
        // Check if clicking on a valid move
        if (this.state.selectedPiece && this.isValidMove(row, col)) {
            this.makeMove(this.state.selectedPiece.row, this.state.selectedPiece.col, row, col);
            return;
        }
        
        // Check if clicking on own piece
        if (this.canSelectPiece(row, col)) {
            this.selectPiece(row, col);
        } else {
            this.clearSelection();
        }
    }

    canSelectPiece(row, col) {
        // In human-vs-ai mode, human only plays as black (player 1)
        if (this.state.gameMode === 'human-vs-ai' && this.state.currentPlayer === 2) {
            return false;
        }
        
        // In ai-vs-ai mode, no selection allowed
        if (this.state.gameMode === 'ai-vs-ai') {
            return false;
        }
        
        return this.state.isPlayerPiece(row, col, this.state.currentPlayer);
    }

    selectPiece(row, col) {
        this.clearSelection();
        
        this.state.selectedPiece = { row, col };
        
        // Highlight selected piece
        const pieceElement = this.getSquareElement(row, col).querySelector('.piece');
        if (pieceElement) {
            pieceElement.classList.add('selected');
        }
        
        // Get and show valid moves
        this.showValidMoves(row, col);
    }

    clearSelection() {
        this.state.selectedPiece = null;
        this.state.validMoves = [];
        
        // Remove all highlights
        document.querySelectorAll('.piece.selected').forEach(p => p.classList.remove('selected'));
        document.querySelectorAll('.square.valid-move').forEach(s => s.classList.remove('valid-move'));
        document.querySelectorAll('.square.capture-move').forEach(s => s.classList.remove('capture-move'));
        document.querySelectorAll('.square.selected').forEach(s => s.classList.remove('selected'));
    }

    async showValidMoves(row, col) {
        try {
            const response = await fetch(`${API_BASE_URL}/game/valid-moves`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    board: this.state.board,
                    position: [row, col],
                    current_player: this.state.currentPlayer
                })
            });
            
            if (response.ok) {
                const data = await response.json();
                this.state.validMoves = data.valid_moves;
                this.highlightValidMoves(data.valid_moves);
            }
        } catch (error) {
            // Fallback to local calculation if server is not available
            console.log('Using local move calculation');
            this.state.validMoves = this.calculateValidMovesLocal(row, col);
            this.highlightValidMoves(this.state.validMoves);
        }
    }

    calculateValidMovesLocal(row, col) {
        const moves = [];
        const piece = this.state.board[row][col];
        const isKing = piece === 3 || piece === 4;
        const isBlack = piece === 1 || piece === 3;
        
        const directions = isKing ? 
            [[-1, -1], [-1, 1], [1, -1], [1, 1]] : 
            (isBlack ? [[1, -1], [1, 1]] : [[-1, -1], [-1, 1]]);
        
        // Check for captures first (mandatory)
        const captures = [];
        for (const [dr, dc] of directions) {
            const jumpRow = row + dr * 2;
            const jumpCol = col + dc * 2;
            const midRow = row + dr;
            const midCol = col + dc;
            
            if (this.isValidPosition(jumpRow, jumpCol) && 
                this.state.board[jumpRow][jumpCol] === 0 &&
                this.isOpponentPiece(midRow, midCol, isBlack ? 1 : 2)) {
                captures.push({ row: jumpRow, col: jumpCol, isCapture: true });
            }
        }
        
        if (captures.length > 0) {
            return captures;
        }
        
        // Regular moves
        for (const [dr, dc] of directions) {
            const newRow = row + dr;
            const newCol = col + dc;
            
            if (this.isValidPosition(newRow, newCol) && 
                this.state.board[newRow][newCol] === 0) {
                moves.push({ row: newRow, col: newCol, isCapture: false });
            }
        }
        
        return moves;
    }

    isValidPosition(row, col) {
        return row >= 0 && row < 8 && col >= 0 && col < 8;
    }

    isOpponentPiece(row, col, player) {
        const piece = this.state.board[row][col];
        if (player === 1) return piece === 2 || piece === 4;
        if (player === 2) return piece === 1 || piece === 3;
        return false;
    }

    highlightValidMoves(moves) {
        moves.forEach(move => {
            const square = this.getSquareElement(move.row, move.col);
            if (square) {
                square.classList.add('valid-move');
                if (move.isCapture) {
                    square.classList.add('capture-move');
                }
            }
        });
    }

    isValidMove(row, col) {
        return this.state.validMoves.some(m => m.row === row && m.col === col);
    }

    async makeMove(fromRow, fromCol, toRow, toCol) {
        const isCapture = Math.abs(fromRow - toRow) === 2;
        
        // Animate the move
        await this.animateMove(fromRow, fromCol, toRow, toCol);
        
        // Update board state
        const piece = this.state.board[fromRow][fromCol];
        this.state.board[fromRow][fromCol] = 0;
        this.state.board[toRow][toCol] = piece;
        
        // Handle capture
        if (isCapture) {
            const midRow = (fromRow + toRow) / 2;
            const midCol = (fromCol + toCol) / 2;
            this.state.board[midRow][midCol] = 0;
        }
        
        // Check for king promotion
        if ((piece === 1 && toRow === 7) || (piece === 2 && toRow === 0)) {
            this.state.board[toRow][toCol] = piece + 2;
        }
        
        // Add to move history
        this.addMoveToHistory(fromRow, fromCol, toRow, toCol, isCapture);
        
        this.clearSelection();
        this.renderPieces();
        
        // Check for additional captures (multi-jump)
        if (isCapture) {
            const additionalCaptures = this.getCaptureMoves(toRow, toCol);
            if (additionalCaptures.length > 0) {
                // Must continue capturing
                this.selectPiece(toRow, toCol);
                this.state.validMoves = additionalCaptures;
                this.highlightValidMoves(additionalCaptures);
                return;
            }
        }
        
        // Check game over
        if (this.checkGameOver()) {
            this.endGame();
            return;
        }
        
        // Switch player
        this.switchPlayer();
        
        // If AI's turn, request AI move
        if (this.shouldAIMove()) {
            await this.requestAIMove();
        }
    }

    getCaptureMoves(row, col) {
        return this.calculateValidMovesLocal(row, col).filter(m => m.isCapture);
    }

    async animateMove(fromRow, fromCol, toRow, toCol) {
        const fromSquare = this.getSquareElement(fromRow, fromCol);
        const toSquare = this.getSquareElement(toRow, toCol);
        const piece = fromSquare.querySelector('.piece');
        
        if (!piece || !toSquare) return;
        
        const fromRect = fromSquare.getBoundingClientRect();
        const toRect = toSquare.getBoundingClientRect();
        
        const deltaX = toRect.left - fromRect.left;
        const deltaY = toRect.top - fromRect.top;
        
        piece.classList.add('animating');
        piece.style.transform = `translate(${deltaX}px, ${deltaY}px)`;
        
        await new Promise(resolve => setTimeout(resolve, 300));
        
        piece.classList.remove('animating');
        piece.style.transform = '';
    }

    addMoveToHistory(fromRow, fromCol, toRow, toCol, isCapture) {
        const moveNumber = this.state.moveHistory.length + 1;
        const piece = this.state.board[toRow][toCol] || this.state.currentPlayer;
        const isBlack = piece === 1 || piece === 3 || (this.state.currentPlayer === 1);
        
        const fromNotation = this.positionToNotation(fromRow, fromCol);
        const toNotation = this.positionToNotation(toRow, toCol);
        const separator = isCapture ? 'x' : '-';
        
        this.state.moveHistory.push({
            number: moveNumber,
            isBlack,
            notation: `${fromNotation}${separator}${toNotation}`
        });
        
        this.updateMoveList();
    }

    positionToNotation(row, col) {
        const colLetter = String.fromCharCode(97 + col);
        const rowNumber = 8 - row;
        return `${colLetter}${rowNumber}`;
    }

    updateMoveList() {
        const moveList = document.getElementById('move-list');
        moveList.innerHTML = '';
        
        this.state.moveHistory.forEach(move => {
            const moveItem = document.createElement('div');
            moveItem.className = 'move-item';
            moveItem.innerHTML = `
                <span class="move-number">${move.number}.</span>
                <div class="move-piece ${move.isBlack ? 'black-piece' : 'white-piece'}"></div>
                <span class="move-text">${move.notation}</span>
            `;
            moveList.appendChild(moveItem);
        });
        
        moveList.scrollTop = moveList.scrollHeight;
    }

    switchPlayer() {
        this.state.currentPlayer = this.state.currentPlayer === 1 ? 2 : 1;
        this.updateGameInfo();
    }

    updateGameInfo() {
        // Update piece counts
        let blackCount = 0, whiteCount = 0;
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const piece = this.state.board[row][col];
                if (piece === 1 || piece === 3) blackCount++;
                if (piece === 2 || piece === 4) whiteCount++;
            }
        }
        this.state.blackCount = blackCount;
        this.state.whiteCount = whiteCount;
        
        document.getElementById('black-count').textContent = blackCount;
        document.getElementById('white-count').textContent = whiteCount;
        
        // Update turn indicator
        const turnIndicator = document.getElementById('turn-indicator');
        turnIndicator.querySelector('span').textContent = 
            this.state.currentPlayer === 1 ? "Black's Turn" : "White's Turn";
        
        // Update player info style
        document.querySelector('.player-black').classList.toggle('active', this.state.currentPlayer === 1);
        document.querySelector('.player-white').classList.toggle('active', this.state.currentPlayer === 2);
    }

    checkGameOver() {
        // Check if either player has no pieces
        if (this.state.blackCount === 0) {
            this.state.winner = 2;
            return true;
        }
        if (this.state.whiteCount === 0) {
            this.state.winner = 1;
            return true;
        }
        
        // Check if current player has no valid moves
        const hasValidMoves = this.playerHasValidMoves(this.state.currentPlayer);
        if (!hasValidMoves) {
            this.state.winner = this.state.currentPlayer === 1 ? 2 : 1;
            return true;
        }
        
        return false;
    }

    playerHasValidMoves(player) {
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                if (this.state.isPlayerPiece(row, col, player)) {
                    const moves = this.calculateValidMovesLocal(row, col);
                    if (moves.length > 0) return true;
                }
            }
        }
        return false;
    }

    endGame() {
        this.state.gameOver = true;
        
        const overlay = document.getElementById('board-overlay');
        const result = document.getElementById('game-result');
        
        if (this.state.winner === 1) {
            result.textContent = '🎉 Black Wins!';
        } else if (this.state.winner === 2) {
            result.textContent = '🎉 White Wins!';
        } else {
            result.textContent = "It's a Draw!";
        }
        
        overlay.classList.add('visible');
    }

    shouldAIMove() {
        if (this.state.gameMode === 'human-vs-ai' && this.state.currentPlayer === 2) {
            return true;
        }
        if (this.state.gameMode === 'ai-vs-ai') {
            return true;
        }
        return false;
    }

    async requestAIMove() {
        this.state.isAIThinking = true;
        document.getElementById('ai-thinking').classList.remove('hidden');
        
        try {
            const response = await fetch(`${API_BASE_URL}/game/ai-move`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    board: this.state.board,
                    current_player: this.state.currentPlayer,
                    mcts_simulations: this.state.mctsSimulations
                })
            });
            
            if (response.ok) {
                const data = await response.json();
                if (data.move) {
                    const [fromRow, fromCol, toRow, toCol] = data.move;
                    await this.makeMove(fromRow, fromCol, toRow, toCol);
                }
            }
        } catch (error) {
            console.error('AI move request failed:', error);
            // Make a random valid move as fallback
            const move = this.getRandomValidMove();
            if (move) {
                await this.makeMove(move.fromRow, move.fromCol, move.toRow, move.toCol);
            }
        } finally {
            this.state.isAIThinking = false;
            document.getElementById('ai-thinking').classList.add('hidden');
        }
    }

    getRandomValidMove() {
        const player = this.state.currentPlayer;
        const allMoves = [];
        
        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                if (this.state.isPlayerPiece(row, col, player)) {
                    const moves = this.calculateValidMovesLocal(row, col);
                    moves.forEach(m => {
                        allMoves.push({
                            fromRow: row,
                            fromCol: col,
                            toRow: m.row,
                            toCol: m.col
                        });
                    });
                }
            }
        }
        
        if (allMoves.length > 0) {
            return allMoves[Math.floor(Math.random() * allMoves.length)];
        }
        return null;
    }

    handleModeChange(e) {
        const btn = e.target.closest('.mode-btn');
        if (!btn) return;
        
        document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        
        this.state.gameMode = btn.dataset.mode;
        
        // Update player type labels
        const blackType = document.getElementById('black-type');
        const whiteType = document.getElementById('white-type');
        
        switch (this.state.gameMode) {
            case 'human-vs-ai':
                blackType.textContent = 'Human';
                whiteType.textContent = 'AI';
                break;
            case 'ai-vs-ai':
                blackType.textContent = 'AI';
                whiteType.textContent = 'AI';
                break;
            case 'human-vs-human':
                blackType.textContent = 'Human';
                whiteType.textContent = 'Human';
                break;
        }
        
        this.newGame();
    }

    async newGame() {
        this.state.reset();
        this.clearSelection();
        this.renderPieces();
        
        document.getElementById('board-overlay').classList.remove('visible');
        document.getElementById('move-list').innerHTML = '';
        
        try {
            await fetch(`${API_BASE_URL}/game/new`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ mode: this.state.gameMode })
            });
        } catch (error) {
            console.log('Server not available, using local game');
        }
        
        // If AI vs AI, start the AI game
        if (this.state.gameMode === 'ai-vs-ai') {
            this.runAIvsAIGame();
        }
    }

    async runAIvsAIGame() {
        while (!this.state.gameOver) {
            await new Promise(resolve => setTimeout(resolve, 500)); // Delay between moves
            if (this.state.gameOver) break;
            await this.requestAIMove();
        }
    }

    undoMove() {
        // TODO: Implement undo functionality
        console.log('Undo not implemented yet');
    }

    async checkServerConnection() {
        const statusDot = document.getElementById('connection-status');
        const statusText = document.getElementById('connection-text');
        
        try {
            const response = await fetch(`${API_BASE_URL}/health`);
            if (response.ok) {
                this.isConnected = true;
                statusDot.classList.add('connected');
                statusText.textContent = '서버 연결됨';
            }
        } catch (error) {
            this.isConnected = false;
            statusDot.classList.remove('connected');
            statusText.textContent = '서버 오프라인 (로컬 모드)';
        }
    }

    async startTraining() {
        try {
            const response = await fetch(`${API_BASE_URL}/training/start`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    num_episodes: 100,
                    mcts_simulations: this.state.mctsSimulations
                })
            });
            
            if (response.ok) {
                document.getElementById('start-training-btn').disabled = true;
                document.getElementById('stop-training-btn').disabled = false;
                this.pollTrainingStatus();
            }
        } catch (error) {
            console.error('Failed to start training:', error);
        }
    }

    async stopTraining() {
        try {
            await fetch(`${API_BASE_URL}/training/stop`, { method: 'POST' });
            document.getElementById('start-training-btn').disabled = false;
            document.getElementById('stop-training-btn').disabled = true;
        } catch (error) {
            console.error('Failed to stop training:', error);
        }
    }

    async pollTrainingStatus() {
        const pollInterval = setInterval(async () => {
            try {
                const response = await fetch(`${API_BASE_URL}/training/status`);
                if (response.ok) {
                    const data = await response.json();
                    
                    document.getElementById('training-episodes').textContent = data.episodes || 0;
                    document.getElementById('training-loss').textContent = 
                        data.loss ? data.loss.toFixed(4) : '-';
                    document.getElementById('training-winrate').textContent = 
                        data.winrate ? `${(data.winrate * 100).toFixed(1)}%` : '-';
                    document.getElementById('training-progress').style.width = 
                        `${data.progress || 0}%`;
                    
                    if (!data.is_training) {
                        clearInterval(pollInterval);
                        document.getElementById('start-training-btn').disabled = false;
                        document.getElementById('stop-training-btn').disabled = true;
                    }
                }
            } catch (error) {
                clearInterval(pollInterval);
            }
        }, 1000);
    }
}

// ===== Initialize Game =====
document.addEventListener('DOMContentLoaded', () => {
    window.game = new CheckersGame();
});
