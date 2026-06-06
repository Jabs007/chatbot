import asyncio
import signal
import os
import json
from app.lib.report_parser import (
    extract_report_data,
    clean_response_for_user,
    prepare_pdf_data,
)
from app.lib.pdf_generator import validate_and_generate_pdf
from app.whatsapp.send import send_whatsapp_document
from dotenv import load_dotenv
from uuid import UUID

import aio_pika
from aio_pika.abc import AbstractIncomingMessage

from langchain_core.messages import HumanMessage, AIMessage

from app.models.service import WhatsAppBotService
from app.models.tables import MessageDirection, MessageType
from app.lib.agent import PHCAgent
from app.whatsapp.send import send_whatsapp_message

# Import the refactored asynchronous service and data class
from .message_queue import RabbitMQService, QueuedMessage

load_dotenv()

# --- Constants ---
ACCESS_TOKEN = os.environ.get("WHATSAPP_ACCESS_TOKEN")


class MessageProcessor:
    """
    Asynchronous background worker for processing queued WhatsApp messages using aio-pika.
    """

    def __init__(self):
        """Initializes the processor and its dependencies."""
        self.agent = None
        self.loop = asyncio.get_event_loop()
        self.connection = None

        # Instantiate the async RabbitMQ service
        self.rabbitmq_service = RabbitMQService()
        self.max_retries = self.rabbitmq_service.max_retries

        self.agent = PHCAgent()
        self.setup_signal_handlers()

    def setup_signal_handlers(self):
        """Sets up graceful shutdown for the asyncio event loop."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(
                sig, lambda s=sig: asyncio.create_task(self.shutdown(s))
            )

    async def shutdown(self, sig: signal.Signals):
        """Gracefully closes connections and stops the worker."""
        print(f"\n🛑 Received signal {sig.name}, shutting down gracefully...")
        if self.connection and not self.connection.is_closed:
            await self.connection.close()

        # Cancel all running tasks except the shutdown task itself
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()

        await asyncio.gather(*tasks, return_exceptions=True)
        self.loop.stop()

    async def process_message_callback(self, message: AbstractIncomingMessage):
        """
        Processes a single queued message with proper transaction management.

        FIXED VERSION:
        - Each database operation in its own transaction
        - No hanging "idle in transaction" states
        - Agent processing happens outside database transactions
        """
        # The context manager automatically ACKs on success or NACKs on failure.
        async with message.process(requeue=False, ignore_processed=True):
            body = message.body
            retry_count = message.headers.get("retry_count", 0)
            queued_message = None

            try:
                message_dict = json.loads(body)
                queued_message = QueuedMessage.from_dict(message_dict)
                print(
                    f"🔄 Processing message {queued_message.id} from {queued_message.whatsapp_number} "
                    f"(Retry {retry_count}/{self.max_retries})"
                )

                # --- STEP 1: Get/create user and session ---
                async with WhatsAppBotService() as service:
                    user = await service.get_user_and_session(
                        whatsapp_number=queued_message.whatsapp_number,
                        whatsapp_message_id=queued_message.id,
                    )
                    # Transaction commits here ✅

                session_id = UUID(user["session_id"])
                user_id = UUID(user["user_id"])

                # --- STEP 2: Save incoming message (only on first attempt) ---
                if retry_count == 0:
                    async with WhatsAppBotService() as service:
                        await service.handle_incoming_message(
                            user_id=user_id,
                            session_id=session_id,
                            message_text=queued_message.message_text,
                            whatsapp_message_id=queued_message.id,
                        )
                        # Transaction commits here ✅

                # --- STEP 3: Get user context (read-only) ---
                async with WhatsAppBotService() as service:
                    user_profile_data = await service.get_user_context(user_id)
                    # Transaction commits here ✅

                # --- STEP 4: Build agent context ---
                agent_context = user_profile_data.get("user", {})
                agent_context.update(
                    {"user_id": str(user_id), "session_id": str(session_id)}
                )

                # --- STEP 5: Get conversation history (read-only) ---
                async with WhatsAppBotService() as service:
                    db_history = await service.messages.get_conversation_history(
                        session_id, limit=10
                    )
                    # Transaction commits here ✅

                # Build chat history
                chat_history = [
                    (
                        HumanMessage(content=msg.text_content)
                        if msg.direction == MessageDirection.INBOUND
                        else AIMessage(content=msg.text_content)
                    )
                    for msg in db_history
                ]

                # --- STEP 6: Invoke agent (NO DATABASE TRANSACTION) ---
                print(f"🤖 Invoking agent for message {queued_message.id}")
                agent_response_text = await self.agent.process_message(
                    whatsapp_number=queued_message.whatsapp_number,
                    user_message=queued_message.message_text,
                    user_context=agent_context,
                    chat_history=chat_history,
                )
                print(f"✅ Agent response received for {queued_message.id}")

                # --- STEP 7: Check for report and generate PDF (NO DATABASE) ---
                report_data = extract_report_data(agent_response_text)

                if report_data:
                    print(f"📊 Report detected: {report_data['title']}")
                    print(f"   Chart type: {report_data['chart_type']}")
                    print(f"   Data rows: {len(report_data['data']['rows'])}")

                    try:
                        # Prepare and generate PDF
                        pdf_data = prepare_pdf_data(report_data)

                        success, result = validate_and_generate_pdf(
                            json_data=json.dumps(pdf_data),
                            whatsapp_number=queued_message.whatsapp_number,
                        )

                        if success:
                            print(f"✅ PDF generated: {result}")

                            # Send PDF via WhatsApp
                            await send_whatsapp_document(
                                to_number=queued_message.whatsapp_number,
                                file_path=result,
                                access_token=ACCESS_TOKEN,
                                phone_number_id=queued_message.phone_number_id,
                                doc_name=f"PHC_Report_{report_data['title'][:30].replace(' ', '_')}",
                            )
                            print(f"📄 PDF sent to {queued_message.whatsapp_number}")
                        else:
                            print(f"❌ PDF generation failed: {result}")
                            # Continue anyway - user still gets text response

                    except Exception as e:
                        print(f"❌ Error in PDF generation: {e}")
                        import traceback

                        traceback.print_exc()
                        # Continue - don't fail the entire message processing
                # --- STEP 10A: Send typing indicator ---

                # --- STEP 8: Clean response (remove report block) ---
                user_response = clean_response_for_user(agent_response_text)

                # --- STEP 9: Save response to database ---
                async with WhatsAppBotService() as service:
                    await service.create_response_message(
                        session_id=session_id,
                        user_id=user_id,
                        response_text=user_response,
                        message_type=MessageType.TEXT,
                    )
                    # Transaction commits here ✅

                # --- STEP 10: Send response via WhatsApp ---
                await send_whatsapp_message(
                    message_text=user_response,
                    to_number=queued_message.whatsapp_number,
                    access_token=ACCESS_TOKEN,
                    phone_number_id=queued_message.phone_number_id,
                )

                print(f"✅ Successfully processed message {queued_message.id}")

            except Exception as e:
                error_msg = str(e)
                msg_id = queued_message.id if queued_message else "Unknown"
                print(f"❌ Error processing message {msg_id}: {error_msg}")

                # Include full traceback for debugging
                import traceback

                traceback.print_exc()

                # --- Asynchronous Retry/Failure Logic ---
                if retry_count >= self.max_retries:
                    print(
                        f"💀 Message {msg_id} exceeded max retries. Sending to failed queue."
                    )
                    await self.rabbitmq_service.send_to_failed_queue(
                        body, error_msg, retry_count
                    )
                else:
                    print(
                        f"🔄 Retrying message {msg_id} (attempt {retry_count + 1}/{self.max_retries})"
                    )
                    await self.rabbitmq_service.send_to_retry(body, retry_count)

    async def main(self):
        """Main worker coroutine to connect to RabbitMQ and start consuming."""
        print("🚀 Starting WhatsApp message processor...")
        self.connection = await aio_pika.connect_robust(
            self.rabbitmq_service.rabbitmq_url, loop=self.loop
        )

        async with self.connection:
            channel = await self.connection.channel()

            # Use the service to declare all queues and exchanges
            await self.rabbitmq_service.setup_queues(channel)

            # Set Quality of Service: process 1 message at a time.
            # Increase this for concurrent processing.
            await channel.set_qos(prefetch_count=1)

            # Get the queue object to consume from
            queue = await channel.get_queue(self.rabbitmq_service.main_queue_name)

            print(f" [*] Waiting for messages in '{queue.name}'. Press CTRL+C to exit")
            await queue.consume(self.process_message_callback)

            # Keep the worker alive indefinitely
            await asyncio.Future()


if __name__ == "__main__":
    processor = MessageProcessor()
    try:
        processor.loop.run_until_complete(processor.main())
    except asyncio.CancelledError:
        print("Asyncio loop was cancelled.")
    finally:
        processor.loop.close()
        print("\n👋 Message processor stopped.")
