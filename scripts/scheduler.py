import asyncio
import clickhouse_connect
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from app.models.service import WhatsAppBotService # Adjust import paths as needed

async def send_whatsapp_alert(whatsapp_number: str, message: str):
    """A placeholder function to simulate sending a WhatsApp message."""
    print("--------------------------------------------------")
    print(f"SENDING WHATSAPP ALERT to {whatsapp_number}:")
    print(message)
    print("--------------------------------------------------")
    
    await asyncio.sleep(1) # Simulate network latency


async def check_and_send_alerts():
    """
    This job runs periodically. It fetches all active alert configurations,
    checks them against ClickHouse, and sends notifications if triggered.
    """
    print("Scheduler: Running job 'check_and_send_alerts'...")
    
    try:
        
        await send_whatsapp_alert("+251911234567", "Hello, this is a test message.")

    except Exception as e:
        print(f"Scheduler: An error occurred during the alert check: {e}")

    
async def main():
    scheduler = AsyncIOScheduler()
    scheduler.add_job(check_and_send_alerts, 'interval', minutes=5)
    scheduler.start()
    print("Scheduler started. Press Ctrl+C to exit.")
    try:
        while True:
            await asyncio.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()

if __name__ == "__main__":
    asyncio.run(main())