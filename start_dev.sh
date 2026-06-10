#!/bin/bash
# PHC Chatbot Development Startup Script

echo "🚀 Starting PHC Chatbot Development Environment"

# Change to project directory
cd "$(dirname "$0")"

# Step 1: Start infrastructure services (PostgreSQL, RabbitMQ, ClickHouse)
echo "📦 Starting Docker services..."
docker-compose up -d postgres rabbitmq clickhouse

# Wait for services to be healthy
echo "⏳ Waiting for services to be ready..."
sleep 10

# Step 2: Check if services are running
echo "📊 Checking service status..."
docker-compose ps

# Step 3: Set environment variables
export DATABASE_URL="postgresql://user:password@localhost:5433/phc_db"
export RABBITMQ_URL="amqp://user:password@localhost:5673/"
export CLICKHOUSE_HOST="localhost"
export CLICKHOUSE_PORT="8123"
export CLICKHOUSE_USERNAME="default"
export CLICKHOUSE_PASSWORD="clickhouse_password"
export OPENAI_API_KEY="your-api-key-here"
export OPENAI_BASE_URL="https://integrate.api.nvidia.com/v1"
export OPENAI_MODEL="qwen/qwen3.5-397b-a17b"
export WHATSAPP_ACCESS_TOKEN="your-whatsapp-token"
export WHATSAPP_VERIFY_TOKEN="phc_webhook_verify_2024"
export PHONE_NUMBER_ID="1121071577762932"

# Step 4: Activate virtual environment (if exists)
if [ -d "venv" ]; then
    echo "🐍 Activating virtual environment..."
    source venv/bin/activate
elif [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Step 5: Start FastAPI app in background
echo "🌐 Starting FastAPI app on http://localhost:8003"
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8003 &
APP_PID=$!

# Wait for app to start
sleep 3

# Step 6: Start worker in background
echo "👷 Starting message worker..."
python -m app.redis.message_processor &
WORKER_PID=$!

echo ""
echo "✅ PHC Chatbot is running!"
echo ""
echo "📍 Access points:"
echo "   - FastAPI Docs: http://localhost:8003/docs"
echo "   - RabbitMQ Management: http://localhost:15673 (user/password)"
echo "   - ClickHouse: http://localhost:8123"
echo "   - Superset: http://localhost:8088 (admin/admin)"
echo ""
echo "🛑 To stop: Press Ctrl+C or run 'docker-compose down'"
echo ""

# Wait for user to press Ctrl+C
wait