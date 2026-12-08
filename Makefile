.PHONY: help dev test test-slow test-models hooks narrative-eval lint simulate train evaluate investigate serve up down
help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'
dev: ## Install with dev + Claude extras
	pip install -e ".[dev,claude]"
test: ## Fast tests (~30 s): simulator, detectors, GNN ops, narrative audit
	pytest -q -m "not slow and not model"
test-slow: ## + tests that train a GNN fixture (investigator, API)
	pytest -q -m "not model"
test-models: ## Everything incl. Qwen drafters and NLI grounding
	RUN_MODEL_TESTS=1 pytest -q
hooks: ## Install pre-commit hooks
	pre-commit install
lint:
	ruff check src tests
simulate: ## Generate a synthetic bank (accounts, KYC, transactions, injected typologies)
	aml simulate
evaluate: ## Saved GNN vs rules vs GBDT on unseen worlds at 1/2/4% capacity
	aml evaluate
train: ## Rules vs GBDT vs temporal GNN (KYC-only / hybrid), inductive eval on an unseen world
	aml train
narrative-eval: ## Fileable-draft rate of local LLM drafters before/after audit-guided repair
	aml narrative-eval
investigate: ## LangGraph investigation of the top alert: aml investigate ACCOUNT_ID
	aml investigate $(ACCOUNT)
serve:
	aml serve
up:
	docker compose up --build -d
down:
	docker compose down
