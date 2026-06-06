#!/usr/bin/env python3
"""
Failed Message Monitor and Recovery Tool

This script helps you monitor and handle permanently failed messages.
Usage:
  python failed_message_monitor.py --list       # List failed messages
  python failed_message_monitor.py --count      # Count failed messages
  python failed_message_monitor.py --retry ID   # Retry specific message by ID
  python failed_message_monitor.py --cleanup    # Remove old failed messages
"""

import argparse
import json
import pika
import os
from datetime import datetime, timedelta
from .message_queue import RabbitMQService, QueuedMessage
from dotenv import load_dotenv

load_dotenv()


class FailedMessageMonitor:
    """Monitor and manage permanently failed messages"""

    def __init__(self):
        self.rabbitmq_service = RabbitMQService()
        self._connect()

    def _connect(self):
        """Establish RabbitMQ connection"""
        credentials = pika.PlainCredentials(
            os.getenv("RABBITMQ_DEFAULT_USER", "user"),
            os.getenv("RABBITMQ_DEFAULT_PASS", "password"),
        )
        parameters = pika.ConnectionParameters(
            os.getenv("RABBITMQ_HOST", "rabbitmq"), credentials=credentials
        )
        self.connection = pika.BlockingConnection(parameters)
        self.channel = self.connection.channel()

        # Ensure failed queue exists
        self.channel.queue_declare(queue="whatsapp_failed_queue", durable=True)

    def count_failed_messages(self):
        """Count messages in the failed queue"""
        try:
            method = self.channel.queue_declare(
                queue="whatsapp_failed_queue", passive=True
            )
            count = method.method.message_count
            print(f"📊 Failed queue contains {count} messages")
            return count
        except Exception as e:
            print(f"❌ Error counting failed messages: {e}")
            return 0

    def list_failed_messages(self, limit=10):
        """List failed messages (non-destructive peek)"""
        print(f"📋 Listing up to {limit} failed messages:")
        print("-" * 80)

        messages_seen = 0

        def callback(ch, method, properties, body):
            nonlocal messages_seen

            try:
                message_data = json.loads(body)
                headers = properties.headers or {}

                failed_at = headers.get("failed_at", "Unknown")
                if failed_at != "Unknown":
                    try:
                        failed_time = datetime.fromtimestamp(float(failed_at))
                        failed_at = failed_time.strftime("%Y-%m-%d %H:%M:%S")
                    except:
                        pass

                print(f"Message ID: {message_data.get('id', 'Unknown')}")
                print(
                    f"WhatsApp Number: {message_data.get('whatsapp_number', 'Unknown')}"
                )
                print(f"Failed At: {failed_at}")
                print(f"Retry Count: {headers.get('final_retry_count', 'Unknown')}")
                print(
                    f"Failure Reason: {headers.get('final_failure_reason', 'Unknown')}"
                )
                print(
                    f"Message Text: {message_data.get('message_text', 'No text')[:100]}..."
                )
                print("-" * 80)

                messages_seen += 1

                # Don't acknowledge - this is just a peek
                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

                if messages_seen >= limit:
                    ch.stop_consuming()

            except Exception as e:
                print(f"❌ Error processing message: {e}")
                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

        try:
            self.channel.basic_qos(prefetch_count=1)
            self.channel.basic_consume(
                queue="whatsapp_failed_queue", on_message_callback=callback
            )
            self.channel.start_consuming()
        except:
            pass  # Expected when we stop consuming

        if messages_seen == 0:
            print("✅ No failed messages found")

    def retry_message_by_id(self, message_id):
        """Retry a specific failed message by putting it back in the main queue"""
        print(f"🔄 Looking for message ID: {message_id}")

        found = False

        def callback(ch, method, properties, body):
            nonlocal found

            try:
                message_data = json.loads(body)

                if message_data.get("id") == message_id:
                    print(f"✅ Found message {message_id}, retrying...")

                    # Send back to main queue with reset retry count
                    retry_service = RabbitMQService()
                    retry_service.enqueue_message(QueuedMessage.from_dict(message_data))

                    # Acknowledge to remove from failed queue
                    ch.basic_ack(delivery_tag=method.delivery_tag)
                    found = True
                    ch.stop_consuming()
                    print(f"🚀 Message {message_id} queued for retry")
                else:
                    # Not the message we want, put it back
                    ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

            except Exception as e:
                print(f"❌ Error processing message: {e}")
                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

        try:
            self.channel.basic_qos(prefetch_count=1)
            self.channel.basic_consume(
                queue="whatsapp_failed_queue", on_message_callback=callback
            )
            self.channel.start_consuming()
        except:
            pass  # Expected when we stop consuming

        if not found:
            print(f"❌ Message ID {message_id} not found in failed queue")

    def cleanup_old_messages(self, days_old=7):
        """Remove failed messages older than specified days"""
        print(f"🧹 Cleaning up failed messages older than {days_old} days...")

        cutoff_time = datetime.now() - timedelta(days=days_old)
        cutoff_timestamp = cutoff_time.timestamp()

        removed_count = 0

        def callback(ch, method, properties, body):
            nonlocal removed_count

            try:
                headers = properties.headers or {}
                failed_at = headers.get("failed_at")

                if failed_at and float(failed_at) < cutoff_timestamp:
                    # Old message, remove it
                    ch.basic_ack(delivery_tag=method.delivery_tag)
                    removed_count += 1
                else:
                    # Keep this message
                    ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

            except Exception as e:
                print(f"❌ Error processing message: {e}")
                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

        # Process all messages in the failed queue
        try:
            method = self.channel.queue_declare(
                queue="whatsapp_failed_queue", passive=True
            )
            total_messages = method.method.message_count

            if total_messages == 0:
                print("✅ No messages to clean up")
                return

            self.channel.basic_qos(prefetch_count=1)
            self.channel.basic_consume(
                queue="whatsapp_failed_queue", on_message_callback=callback
            )

            # Process all messages
            processed = 0
            while processed < total_messages:
                self.connection.process_data_events(time_limit=1)
                processed += 1

        except Exception as e:
            print(f"❌ Error during cleanup: {e}")

        print(f"✅ Cleaned up {removed_count} old failed messages")

    def close(self):
        """Close the connection"""
        if self.connection and self.connection.is_open:
            self.connection.close()


def main():
    parser = argparse.ArgumentParser(
        description="Monitor and manage failed WhatsApp messages"
    )
    parser.add_argument("--list", action="store_true", help="List failed messages")
    parser.add_argument("--count", action="store_true", help="Count failed messages")
    parser.add_argument("--retry", type=str, help="Retry message by ID")
    parser.add_argument(
        "--cleanup",
        type=int,
        nargs="?",
        const=7,
        help="Clean up messages older than N days (default: 7)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Limit number of messages to list (default: 10)",
    )

    args = parser.parse_args()

    if not any([args.list, args.count, args.retry, args.cleanup is not None]):
        parser.print_help()
        return

    monitor = FailedMessageMonitor()

    try:
        if args.count:
            monitor.count_failed_messages()

        if args.list:
            monitor.list_failed_messages(args.limit)

        if args.retry:
            monitor.retry_message_by_id(args.retry)

        if args.cleanup is not None:
            monitor.cleanup_old_messages(args.cleanup)

    finally:
        monitor.close()


if __name__ == "__main__":
    main()
