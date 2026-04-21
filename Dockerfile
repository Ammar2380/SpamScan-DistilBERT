FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Setup user
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Fix permissions
RUN chown -R appuser:appuser /app
USER appuser

# Set environment variables
ENV PORT=7860
EXPOSE 7860

# Launch the app
CMD ["python", "app.py"]