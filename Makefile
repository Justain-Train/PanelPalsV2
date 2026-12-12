.PHONY: help build up down logs restart shell test clean prod-build prod-up prod-down

help:
	@echo "PanelPals V2 - Docker Commands"
	@echo ""
	@echo "Development:"
	@echo "  make build       - Build Docker images"
	@echo "  make up          - Start containers"
	@echo "  make down        - Stop containers"
	@echo "  make logs        - View container logs"
	@echo "  make restart     - Restart containers"
	@echo "  make shell       - Open shell in backend container"
	@echo "  make test        - Run tests in container"
	@echo "  make clean       - Remove containers and volumes"
	@echo ""
	@echo "Production:"
	@echo "  make prod-build  - Build production image"
	@echo "  make prod-up     - Run production container"
	@echo "  make prod-down   - Stop production container"
	@echo ""

build:
	docker compose build

up:
	docker compose up -d
	@echo "Backend running at http://localhost:8000"
	@echo "View logs with: make logs"

down:
	docker compose down

logs:
	docker compose logs -f backend

restart:
	docker compose restart backend

shell:
	docker compose exec backend bash

test:
	docker compose exec backend pytest backend/tests --no-cov -q

clean:
	docker compose down -v
	docker system prune -f

prod-build:
	docker compose -f docker-compose.prod.yml build

prod-up:
	docker compose -f docker-compose.prod.yml up -d
	@echo "Production backend running at http://localhost:8000"

prod-down:
	docker compose -f docker-compose.prod.yml down
