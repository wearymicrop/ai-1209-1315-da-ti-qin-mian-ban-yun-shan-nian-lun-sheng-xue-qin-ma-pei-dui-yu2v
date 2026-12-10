FROM python:3.11-slim

WORKDIR /opt/cello_bridge
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/cello_bridge/src

COPY src /opt/cello_bridge/src
COPY data /opt/cello_bridge/data
COPY pyproject.toml requirements.txt /opt/cello_bridge/

COPY tests ./tests
EXPOSE 8000
CMD ["python", "-m", "cello_bridge.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
