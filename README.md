# PHC Chatbot - Mzima AI WhatsApp Health Assistant

A comprehensive AI-powered health information system that uses WhatsApp as a communication channel to provide public health data, reports, and insights to healthcare workers and administrators in Kenya.

## Overview

This system integrates:

- **FastAPI** backend for API endpoints
- **LangGraph** for stateful AI agent workflows
- **WhatsApp Business API** for user communication
- **PostgreSQL** for relational data (users, sessions, messages)
- **RabbitMQ** for message queue processing
- **ClickHouse** for analytics and PHC (Public Health Coverage) data
- **Superset** for data visualization and dashboards
- **NVIDIA NIM** API for Qwen LLM integration

## Architecture

```text
User (WhatsApp) → Webhook → FastAPI → RabbitMQ → Worker → AI Agent → Tools → Databases
                                                        ↓
                                                    Superset (Visualizations)
```

## Services & Ports

| Service | Port | Description |
| ------- | ---- | ----------- |
| FastAPI App | 8003 (dev) / 8001 (docker) | Main API server |
| PostgreSQL | 5433 | User and session data |
| RabbitMQ | 5673 / 15673 | Message queue + management UI |
| ClickHouse | 8123 / 9000 | Analytics database |
| Superset | 8088 | BI dashboards |

## Prerequisites

- Docker Desktop (for PostgreSQL, RabbitMQ, ClickHouse, Superset)
- Python 3.11+
- NVIDIA API key (for Qwen model)
- WhatsApp Business API credentials

## Quick Start

### Development Mode (PowerShell)

```powershell
.\run_local.ps1
```

This script automatically:

1. Starts all Docker services
2. Sets environment variables
3. Seeds sample data into ClickHouse
4. Starts the FastAPI server
5. Starts the message worker

### Manual Setup

1. **Start Docker services:**

```powershell
docker-compose up -d postgres rabbitmq clickhouse superset-db superset
```

2. **Install Python dependencies:**

```powershell
pip install -r requirements.txt
```

3. **Configure environment variables:**
Copy `.env.example` to `.env` and update credentials:

```powershell
cp .env.example .env
```

4. **Seed ClickHouse data:**

```powershell
python scripts/seed_data.py
```

5. **Start the FastAPI server:**

```powershell
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8003
```

6. **Start the worker:**

```powershell
python -m app.redis.message_processor
```

## Project Structure

```text
PHC_Chatbot-main/
├── main.py                 # FastAPI application entry point
├── docker-compose.yml      # Docker services configuration
├── requirements.txt        # Python dependencies
├── run_local.ps1          # PowerShell startup script
├── .env                    # Environment variables
├── app/
│   ├── lib/               # Core business logic
│   │   ├── agent.py       # LangGraph AI agent
│   │   ├── tools.py       # Agent tools (DB queries, PDF generation)
│   │   ├── ai.py          # LLM configuration
│   │   ├── semantic.py    # Semantic search for PHC data
│   │   ├── pdf_generator.py  # Report PDF generation
│   │   └── report_parser.py  # Parse AI responses for reports
│   ├── redis/
│   │   ├── message_processor.py  # Background worker
│   │   ├── message_queue.py      # RabbitMQ integration
│   │   └── failed_messages.py    # Dead letter queue
│   ├── models/
│   │   ├── service.py     # Database service layer
│   │   ├── tables.py      # SQLAlchemy models
│   │   └── db.py          # Database connection
│   └── whatsapp/
│       └── send.py        # WhatsApp message sending
├── scripts/
│   ├── seed_data.py       # ClickHouse sample data
│   ├── init_superset.py   # Superset initialization
│   └── setup_database.py  # PostgreSQL schema setup
├── superset/              # Superset configuration
└── migrations/            # Alembic database migrations
```

## Features

### AI Agent Capabilities

- **Natural Language Querying**: Users ask health questions in plain English
- **PHC Data Analysis**: Query imputed health coverage scores by county, facility, etc.
- **Report Generation**: Automatic PDF report creation with charts
- **Semantic Search**: Find relevant health documents and guidelines
- **Stateful Conversations**: Context-aware multi-turn dialogues

### WhatsApp Integration

- **Interactive Lists**: Menu-driven navigation for common queries
- **Button Replies**: Quick action buttons
- **Document Delivery**: Send PDF reports directly via WhatsApp
- **Typing Indicators**: Better UX with read/typing status

### Data Tools

- **ClickHouse Analytics**: Fast queries on large PHC datasets
- **PostgreSQL ORM**: SQLAlchemy with Alembic migrations
- **Geospatial Analysis**: County/sub-county level health facility data
- **Superset Dashboards**: Pre-built visualizations

## API Endpoints

| Endpoint | Method | Description |
| -------- | ------ | ----------- |
| `/` | GET | Landing page |
| `/chat` | POST | Direct chat endpoint |
| `/webhook` | GET/POST | WhatsApp webhook (verify + receive) |

## Environment Variables

```env
# Database
DATABASE_URL=postgresql://user:password@localhost:5432/phc_db

# RabbitMQ
RABBITMQ_URL=amqp://user:password@localhost:5673/

# NVIDIA AI
NVIDIA_API_KEY=nvapi-xxx
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=qwen/qwen3.5-397b-a17b

# WhatsApp
WHATSAPP_ACCESS_TOKEN=xxx
WHATSAPP_VERIFY_TOKEN=phc_webhook_verify_2024
PHONE_NUMBER_ID=xxx

# ClickHouse
CLICKHOUSE_HOST=localhost
CLICKHOUSE_PORT=8123
CLICKHOUSE_USERNAME=default
CLICKHOUSE_PASSWORD=xxx

# Superset
SUPERSET_URL=http://localhost:8088
SUPERSET_USERNAME=admin
SUPERSET_PASSWORD=admin
```

## Stopping Services

### If using run_local.ps1

Close the PowerShell window or press any key when prompted.

### If using Docker manually

```powershell
docker-compose down
```

### Stop background jobs (PowerShell)

```powershell
Get-Job | Stop-Job; Get-Job | Remove-Job
```

## Development

### Adding New Tools to the Agent

1. Define the tool in `app/lib/tools.py` using the `@tool` decorator
2. Add it to the `all_tools` list
3. The agent will automatically discover and use it

### Database Migrations

```powershell
# PostgreSQL (Alembic)
alembic revision --autogenerate -m "description"
alembic upgrade head

# ClickHouse schema changes are manual (no ORM)
```

### Testing

```powershell
# Test webhook locally (requires ngrok)
ngrok http 8003

# Run seed script to populate ClickHouse
python scripts/seed_data.py
```

## Troubleshooting

### Docker services not starting

```powershell
docker-compose logs -f
docker-compose down && docker-compose up -d
```

### "Idle in transaction" errors

The application now uses proper transaction management with context managers. Each service operation commits automatically.

### ClickHouse connection refused

Ensure ClickHouse container is running: `docker-compose ps`
Check credentials in `.env` match `CLICKHOUSE_PASSWORD` in docker-compose.yml

### WhatsApp webhook not receiving messages

1. Verify webhook URL is HTTPS (use ngrok for local dev)
2. Check webhook verification token matches `WHATSAPP_VERIFY_TOKEN`
3. Ensure `PHONE_NUMBER_ID` is correct

## License

Proprietary - PHC Project

## Contact

PHC Project
PLOT NO. 209/184 LOWER HILL ROAD, NAIROBI, Nairobi, KE

