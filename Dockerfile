# Dashboard-only image (M9): the Streamlit replay app, its stored inputs and the light dependencies.
# No PyTorch, no Chronos-2 weights, no raw data, no notebooks. The app never runs a model.
#
#   docker build -t moroccan-energy-dashboard .
#   docker run --rm -p 8501:8501 moroccan-energy-dashboard     # then open http://localhost:8501
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM's wheel links against the OpenMP runtime, which the slim image lacks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (better layer caching), pinned to the versions of the verified clean environment.
COPY pyproject.toml README.md LICENSE requirements-tested-clean-env.txt ./
COPY src ./src
RUN pip install -c requirements-tested-clean-env.txt -e ".[app,forecast]"

# Only what the dashboard reads (see moroccan_energy.app_data.load_app_data).
COPY .streamlit ./.streamlit
COPY app ./app
COPY data/processed ./data/processed
COPY reports/phase2 ./reports/phase2
COPY reports/phase3a ./reports/phase3a
COPY reports/m4 ./reports/m4
COPY reports/m7 ./reports/m7
COPY reports/m8 ./reports/m8

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)" || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
