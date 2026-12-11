.PHONY: mlflow mlflow-stop

MLFLOW_URL = http://127.0.0.1:5000

mlflow:
	@set -eu; \
	if curl -fsS $(MLFLOW_URL)/health >/dev/null 2>&1; then \
		echo "MLflow est déjà démarré."; \
	else \
		echo "Démarrage du serveur MLflow..."; \
		nohup mlflow server \
			--backend-store-uri sqlite:///mlflow.db \
			--host 127.0.0.1 \
			--port 5000 \
			> mlflow.log 2>&1 & \
		echo $$! > mlflow.pid; \
		attempt=0; \
		until curl -fsS $(MLFLOW_URL)/health >/dev/null 2>&1; do \
			attempt=$$((attempt + 1)); \
			if [ $$attempt -ge 30 ]; then \
				echo "Erreur : MLflow ne répond pas après 30 secondes."; \
				cat mlflow.log; \
				exit 1; \
			fi; \
			sleep 1; \
		done; \
		echo "MLflow démarré avec succès."; \
		curl -fsS $(MLFLOW_URL)/health; \
		echo; \
	fi

mlflow-stop:
	@echo "Arrêt du serveur MLflow..."
	@if [ -f mlflow.pid ]; then \
		kill "$$(cat mlflow.pid)" 2>/dev/null || true; \
		rm -f mlflow.pid; \
	else \
		pids="$$(pgrep -f '[m]lflow server.*--port 5000' || true)"; \
		if [ -n "$$pids" ]; then \
			for pid in $$pids; do kill "$$pid" 2>/dev/null || true; done; \
		else \
			echo "Aucun processus MLflow identifié."; \
		fi; \
	fi
	@sleep 2
	@if curl -fsS $(MLFLOW_URL)/health >/dev/null 2>&1; then \
		echo "Attention : le serveur répond encore."; \
	else \
		echo "Serveur MLflow arrêté."; \
	fi
