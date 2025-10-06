include .env
export

.PHONY: run

CONTAINER_NAME=rapids_dev
IMAGE_NAME=rapids_dev:latest

run:
	@if [ "$$(docker ps -a -q -f name=$(CONTAINER_NAME))" ]; then \
		echo "El contenedor '$(CONTAINER_NAME)' ya existe."; \
		if [ "$$(docker ps -q -f name=$(CONTAINER_NAME))" ]; then \
			echo "Ya está corriendo. Entrando..."; \
			docker exec -it $(CONTAINER_NAME) /bin/bash; \
		else \
			echo "Iniciando contenedor existente..."; \
			docker start -ai $(CONTAINER_NAME); \
		fi; \
	else \
		echo "🆕 No existe el contenedor. Construyendo imagen y creando nuevo..."; \
		docker build -t $(IMAGE_NAME) .; \
		docker run --gpus all -it --name $(CONTAINER_NAME) -v "$$(pwd -W):/workspace" $(IMAGE_NAME); \
	fi

rebuild:
	@echo "🔄 Reconstruyendo imagen y recreando contenedor..."
	-docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	docker build -t $(IMAGE_NAME) .
	docker run --gpus all -it --name $(CONTAINER_NAME) -v "$$(pwd -W):/workspace" $(IMAGE_NAME)