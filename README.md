# Checkers AlphaZero

🎮 **체커(Checkers) 게임 with AlphaZero 강화학습 AI**

웹 브라우저에서 플레이 가능한 체커 게임과 AlphaZero 알고리즘 기반 AI 시스템입니다.

[![GitHub Pages](https://img.shields.io/badge/demo-GitHub%20Pages-blue)](https://YOUR_USERNAME.github.io/checkers-alphazero/frontend/)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 프로젝트 개요

전통 보드게임인 체커를 HTML/JavaScript로 구현하고, DeepMind의 AlphaZero 알고리즘을 참조한 강화학습 AI를 개발했습니다.

### 주요 특징

- ✨ **순수 웹 기반**: 브라우저만으로 즉시 플레이 가능
- 🤖 **AlphaZero AI**: MCTS + 딥러닝 결합
- 🎨 **Modern UI**: 다크 모드, Glassmorphism 디자인
- 🧠 **셀프플레이 학습**: AI가 스스로 학습
- 🎯 **3가지 모드**: Human vs AI, AI vs AI, Human vs Human

---

## 🎮 데모

![게임 화면](https://raw.githubusercontent.com/YOUR_USERNAME/checkers-alphazero/main/screenshots/gameplay.png)

**온라인 데모**: [https://YOUR_USERNAME.github.io/checkers-alphazero/frontend/](https://YOUR_USERNAME.github.io/checkers-alphazero/frontend/)

---

## 🚀 빠른 시작

### 1. 프론트엔드만 사용 (백엔드 없이)

```bash
# 저장소 클론
git clone https://github.com/YOUR_USERNAME/checkers-alphazero.git
cd checkers-alphazero

# 브라우저에서 frontend/index.html 열기
```

프론트엔드는 백엔드 없이도 작동하며, AI는 클라이언트 측 로직으로 대체됩니다.

### 2. 전체 시스템 (백엔드 포함)

```bash
# 백엔드 의존성 설치
cd backend
pip install -r requirements.txt

# (선택) PyTorch 설치 - 신경망 학습용
pip install torch --index-url https://download.pytorch.org/whl/cpu

# FastAPI 서버 실행
python main.py
# → http://localhost:8000 에서 서버 시작

# 브라우저에서 frontend/index.html 열기
```

---

## 🏗️ 프로젝트 구조

```
checkers-alphazero/
├── frontend/
│   ├── index.html          # 메인 HTML
│   ├── styles.css          # 스타일시트
│   └── game.js             # 게임 로직
├── backend/
│   ├── main.py             # FastAPI 서버
│   ├── game_logic.py       # 체커 규칙
│   ├── checkers_env.py     # 강화학습 환경
│   ├── mcts.py             # Monte Carlo Tree Search
│   ├── neural_network.py   # CNN 신경망
│   ├── alphazero.py        # 학습 파이프라인
│   └── requirements.txt    # Python 의존성
└── models/                 # 학습된 모델 (자동 생성)
```

---

## 💡 핵심 기능

### 1. 완벽한 체커 게임

- ✅ 8×8 표준 체커 규칙
- ✅ 일반 피스 / 킹 피스
- ✅ 필수 점프 (강제 잡기)
- ✅ 연속 점프 (Multi-jump)
- ✅ 킹 자동 승격

### 2. AlphaZero AI

**Monte Carlo Tree Search (MCTS)**
```
UCB = Q + c_puct × P × √(N_parent) / (1 + N)
```

**신경망 구조**
- Input: 6×8×8 (6채널: 현재/상대 피스, 킹, 플레이어 표시)
- Architecture: Conv + 4 Residual Blocks
- Output: Policy (256-dim) + Value (scalar)

**셀프플레이 학습**
1. MCTS로 게임 진행 → 데이터 수집
2. 정책/가치 손실 최소화 → 신경망 학습
3. 새 모델 vs 이전 모델 평가

### 3. 게임 모드

| 모드 | 설명 |
|------|------|
| Human vs AI | 사용자(흑색) vs AI(백색) |
| AI vs AI | 두 AI가 자동 대전 (학습용) |
| Human vs Human | 로컬 2인 대전 |

---

## 🔬 기술 스택

### Frontend
- HTML5, CSS3 (Glassmorphism)
- Vanilla JavaScript (ES6+)
- Fetch API

### Backend
- Python 3.8+
- FastAPI (REST API)
- NumPy (행렬 연산)
- PyTorch (딥러닝, 선택)

### AI
- Monte Carlo Tree Search
- Residual CNN
- Self-play Training

---

## 📚 API 문서

서버 실행 후 `http://localhost:8000/docs`에서 Swagger UI 확인 가능

### 주요 엔드포인트

| Method | Endpoint | 설명 |
|--------|----------|------|
| GET | `/api/health` | 서버 상태 확인 |
| POST | `/api/game/new` | 새 게임 시작 |
| POST | `/api/game/move` | 이동 실행 |
| POST | `/api/game/ai-move` | AI 이동 요청 |
| POST | `/api/training/start` | 학습 시작 |
| GET | `/api/training/status` | 학습 상태 |

---

## 🎓 AlphaZero 알고리즘

### 1. MCTS 탐색

```python
for simulation in range(num_simulations):
    node = root
    # 1. Selection: UCB로 최선 자식 선택
    while node.is_expanded:
        node = node.select_child()
    
    # 2. Expansion: 정책/가치 평가
    policy, value = neural_network(state)
    node.expand(policy)
    
    # 3. Backup: 가치 역전파
    node.backpropagate(value)
```

### 2. 신경망 학습

```python
# 손실 함수
policy_loss = CrossEntropy(predicted_policy, mcts_policy)
value_loss = MSE(predicted_value, game_result)
total_loss = policy_loss + value_loss

# 최적화
optimizer.zero_grad()
total_loss.backward()
optimizer.step()
```

---

## 📊 성능

| 항목 | 수치 |
|------|------|
| 게임 시작 | < 1초 |
| AI 응답 (100 sims) | 1-3초 |
| 모델 크기 | ~5MB |
| 코드 라인 | ~3,700 줄 |

---

## 🛠️ 개발 가이드

### 의존성 설치

```bash
cd backend
pip install -r requirements.txt
```

### 테스트 실행

```bash
# 게임 로직 테스트
python -c "from game_logic import CheckersGame; g = CheckersGame(); print(g)"

# 환경 테스트
python -c "from checkers_env import CheckersEnv; env = CheckersEnv(); print('OK')"

# MCTS 테스트
python -c "from mcts import RandomMCTS; from checkers_env import CheckersEnv; env = CheckersEnv(); env.reset(); mcts = RandomMCTS(10); action, policy = mcts.search(env); print(f'Action: {action}')"
```

### 서버 실행

```bash
cd backend
python main.py
```

---

## 🤝 기여 방법

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

---

## 🙏 참고 자료

- [AlphaZero Paper](https://www.science.org/doi/10.1126/science.aar6404) - DeepMind, 2018
- [LightZero](https://github.com/opendilab/LightZero) - OpenDILab
- [FastAPI](https://fastapi.tiangolo.com/)
- [PyTorch](https://pytorch.org/)

---

## 📧 문의

프로젝트 관련 문의사항은 GitHub Issues를 이용해주세요.

**GitHub**: [https://github.com/YOUR_USERNAME/checkers-alphazero](https://github.com/YOUR_USERNAME/checkers-alphazero)

---

**Made with ❤️ using AlphaZero**
