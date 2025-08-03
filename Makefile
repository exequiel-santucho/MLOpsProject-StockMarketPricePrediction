.PHONY: format lint

format:
	black .
	isort .

lint:
	pylint **/*.py
