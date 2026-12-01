
.DEFAULT_GOAL := help

COMPOSE_DEV = docker compose -p knowflow-dev \
    -f compose.yml -f compose.dev.yml

COMPOSE_PROD = docker compose -p knowflow-prod \
    -f compose.yml

# -------------------------
# Infrastructure
# -------------------------

.PHONY: up down restart logs build ps db

up: ## Start development environment
	$(COMPOSE_DEV) up -d --build

down: ## Stop development environment
	$(COMPOSE_DEV) down

restart: ## Restart development environment
	$(COMPOSE_DEV) restart

logs: ## Follow development logs
	$(COMPOSE_DEV) logs -f

build: ## Build development images
	$(COMPOSE_DEV) build

ps: ## Show development containers
	$(COMPOSE_DEV) ps

db: ## Start development PostgreSQL
	$(COMPOSE_DEV) up -d db

# -------------------------
# Production
# -------------------------

.PHONY: prod-up prod-down prod-logs prod-ps prod-build

prod-up: ## Start production environment
	$(COMPOSE_PROD) up -d --build

prod-down: ## Stop production environment
	$(COMPOSE_PROD) down

prod-logs: ## Follow production logs
	$(COMPOSE_PROD) logs -f

prod-ps: ## Show production containers
	$(COMPOSE_PROD) ps

prod-build: ## Build production images
	$(COMPOSE_PROD) build

# -------------------------
# Database migrations
# -------------------------

.PHONY: migrate prod-migrate migrate-create

migrate: ## Apply development database migrations
	$(COMPOSE_DEV) exec api uv run alembic upgrade head

prod-migrate: ## Apply production database migrations
	$(COMPOSE_PROD) exec api alembic upgrade head

migrate-create: ## Create a new Alembic migration (message="...")
	@test -n "$(message)" || (echo "Usage: make migrate-create message='migration description'"; exit 1)
	uv run alembic revision --autogenerate -m "$(message)"

# -------------------------
# Tests
# -------------------------

.PHONY: test test-unit test-integration

test: db ## Run all tests
	uv run pytest -v

test-unit: ## Run unit tests
	uv run pytest tests/unit -v

test-integration: db ## Run integration tests
	uv run pytest tests/integration -v

# -------------------------
# Code quality
# -------------------------

.PHONY: lint format format-check typecheck check check-all

lint: ## Run Ruff lint
	uv run ruff check .

format: ## Format source code
	uv run ruff format .

format-check: ## Check code formatting
	uv run ruff format --check .

typecheck: ## Run BasedPyright
	uv run basedpyright

check: lint format-check typecheck test-unit ## Run fast validation

check-all: check test-integration ## Run complete validation

# -------------------------
# Help
# -------------------------

.PHONY: help

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*##"} \
		/^[a-zA-Z_-]+:.*##/ { \
			printf "  %-20s %s\n", $$1, $$2 \
		}' $(MAKEFILE_LIST)

