.PHONY: help setup-backend setup-frontend setup-workers dev-backend dev-frontend test lint typecheck openapi docker-up docker-down

help:
	@echo "Musica commands:"
	@echo "  make setup-backend   Install backend dependencies with uv"
	@echo "  make setup-frontend  Install frontend dependencies with pnpm"
	@echo "  make setup-workers   Initialize isolated uv worker venvs"
	@echo "  make dev-backend     Start FastAPI backend (port 8000)"
	@echo "  make dev-frontend    Start Vite frontend (port 5173)"
	@echo "  make lint            Run ruff + frontend eslint/tsc"
	@echo "  make test            Run backend pytest suite (Mock + Real Stage 1/4/7)"
	@echo "  make openapi         Export OpenAPI JSON & regenerate frontend TS types"
	@echo "  make docker-up       Build and launch full Docker Compose stack"
	@echo "  make docker-down     Stop Docker Compose stack"

setup-backend:
	cd backend && uv sync --dev

setup-frontend:
	cd frontend && pnpm install

setup-workers:
	bash scripts/setup_workers.sh

dev-backend:
	cd backend && uv run uvicorn musica.main:app --reload --timeout-graceful-shutdown 2 --host 0.0.0.0 --port 8000

dev-frontend:
	cd frontend && pnpm dev --host 0.0.0.0 --port 5173

lint:
	cd backend && uv run ruff check src tests
	cd backend && uv run mypy src
	cd frontend && pnpm typecheck

test:
	cd backend && uv run pytest -v

openapi:
	cd backend && uv run python -c "import json; from musica.main import app; print(json.dumps(app.openapi(), indent=2))" > ../frontend/openapi.json
	cd frontend && pnpm gen:api

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
