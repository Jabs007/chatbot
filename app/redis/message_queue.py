import os
import json
import uuid
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional
import os
import json
import asyncio
from typing import Dict, Any

import aio_pika
from aio_pika.abc import AbstractChannel


# --- Message Dataclass ---
@dataclass
class QueuedMessage:
    """Structure for messages in the queue"""

    # Fields without default values
    whatsapp_number: str
    message_text: str
    phone_number_id: str
    whatsapp_message_id: str

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    image_base64: Optional[str] = None
    timestamp: str = ""
    retry_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QueuedMessage":
        return cls(**data)


class RabbitMQService:
    """Asynchronous RabbitMQ service for WhatsApp messages using aio-pika"""

    def __init__(self):
        """Initializes the connection parameters."""
        self.rabbitmq_url = os.getenv("RABBITMQ_URL", "amqp://user:password@rabbitmq/")

        # Define queue and exchange names
        self.main_exchange_name = "whatsapp_exchange"
        self.main_queue_name = "whatsapp_queue"

        self.dlx_exchange_name = "whatsapp_dlx"
        self.retry_queue_name = "whatsapp_retry_queue"
        self.failed_queue_name = "whatsapp_failed_queue"

        # Retry configuration
        self.retry_delay_ms = 30000  # 30 seconds
        self.max_retries = 5

    async def _get_connection(self):
        """Establishes and returns an async connection."""
        return await aio_pika.connect_robust(self.rabbitmq_url)

    async def setup_queues(self, channel: AbstractChannel):
        """
        Declares all necessary exchanges and queues on a given channel.
        This is typically called once when a consumer starts.
        """
        print("🔧 Configuring RabbitMQ topology...")

        # 1. Dead Letter Exchange (for retries)
        dlx_exchange = await channel.declare_exchange(
            self.dlx_exchange_name, aio_pika.ExchangeType.FANOUT, durable=True
        )

        # 2. Retry Queue (holds messages before they are sent back to the main queue)
        retry_queue = await channel.declare_queue(
            self.retry_queue_name,
            durable=True,
            arguments={
                "x-message-ttl": self.retry_delay_ms,
                "x-dead-letter-exchange": self.main_exchange_name,
            },
        )
        await retry_queue.bind(dlx_exchange)

        # 3. Main Exchange
        main_exchange = await channel.declare_exchange(
            self.main_exchange_name, aio_pika.ExchangeType.DIRECT, durable=True
        )

        # 4. Main Queue (where new messages are consumed from)
        main_queue = await channel.declare_queue(
            self.main_queue_name,
            durable=True,
            arguments={"x-dead-letter-exchange": self.dlx_exchange_name},
        )
        await main_queue.bind(main_exchange, routing_key=self.main_queue_name)

        # 5. Failed Queue (for messages that have exhausted all retries)
        await channel.declare_queue(self.failed_queue_name, durable=True)

        print("✅ RabbitMQ topology configured successfully.")

    async def enqueue_message(self, message: QueuedMessage):
        """Asynchronously adds a message to the processing queue."""
        try:
            async with await self._get_connection() as connection:
                async with connection.channel() as channel:
                    message_body = json.dumps(message.to_dict()).encode()

                    await channel.default_exchange.publish(
                        aio_pika.Message(
                            body=message_body,
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                            headers={"retry_count": 0},
                        ),
                        routing_key=self.main_queue_name,
                    )
                    print(
                        f"📤 Queued message {message.id} for {message.whatsapp_number}"
                    )
        except Exception as e:
            print(f"❌ Failed to enqueue message: {e}")
            raise

    async def send_to_failed_queue(
        self, message_body: bytes, error_reason: str, retry_count: int
    ):
        """Send a permanently failed message to the failed queue."""
        try:
            async with await self._get_connection() as connection:
                async with connection.channel() as channel:
                    await channel.default_exchange.publish(
                        aio_pika.Message(
                            body=message_body,
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                            headers={
                                "final_failure_reason": str(error_reason),
                                "failed_at": str(asyncio.get_event_loop().time()),
                                "final_retry_count": retry_count,
                            },
                        ),
                        routing_key=self.failed_queue_name,
                    )
                    print(
                        f"💀 Message sent to permanent failure queue after {retry_count} retries."
                    )
        except Exception as e:
            print(f"❌ Failed to send message to failed queue: {e}")

    async def send_to_retry(self, message_body: bytes, current_retry_count: int):
        """Send a message to the retry exchange with an incremented retry count."""
        try:
            async with await self._get_connection() as connection:
                async with connection.channel() as channel:
                    new_retry_count = current_retry_count + 1

                    dlx_exchange = await channel.get_exchange(self.dlx_exchange_name)

                    await dlx_exchange.publish(
                        aio_pika.Message(
                            body=message_body,
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                            headers={"retry_count": new_retry_count},
                        ),
                        routing_key="",  # Routing key is ignored by fanout exchanges
                    )
                    print(
                        f"↪️ Message queued for retry {new_retry_count}/{self.max_retries}"
                    )
        except Exception as e:
            print(f"❌ Failed to send message for retry: {e}")
