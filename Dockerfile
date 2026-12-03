# One image for the twin and the replay; compose.yaml chooses the command. The data is mounted at run time.
FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Editable install: rdt.config finds config/default.yaml relative to the source tree.
RUN pip install --no-cache-dir -e ".[mqtt]"
COPY config ./config

EXPOSE 8050
