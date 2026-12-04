# Full deployment: trained PPO/DQN agents + LSTM forecaster available in the dashboard.
# Needs about 2 GB RAM (Render "Standard" or any VPS), because of PyTorch.
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8501
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8501\")}/_stcore/health')"
CMD streamlit run app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true
