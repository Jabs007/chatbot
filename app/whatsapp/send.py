import httpx
import aiohttp
import aiofiles
import asyncio


async def send_whatsapp_message(
    to_number: str, message_text: str, access_token: str, phone_number_id: str
):
    """
    Sends a text message to a WhatsApp number using the Graph API (async).
    """

    if not access_token or not phone_number_id:
        print("❌ Missing WhatsApp API credentials. Cannot send message.")
        return

    url = f"https://graph.facebook.com/v18.0/{phone_number_id}/messages"

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }

    payload = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"body": message_text},
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            print(f"✅ Message sent to {to_number}: {response.json()}")

    except httpx.RequestError as e:
        print(f"❌ Error sending message to {to_number}: {e}")
    except httpx.HTTPStatusError as e:
        print(f"❌ HTTP error: {e.response.status_code} - {e.response.text}")


async def send_whatsapp_document(
    to_number: str,
    file_path: str,
    access_token: str,
    phone_number_id: str,
    doc_name: str = "doc",
    caption: str = "",
):
    """
    Uploads a document to WhatsApp servers and then sends it to a user.
    Async version using aiohttp for non-blocking I/O.
    """
    if not access_token or not phone_number_id:
        print("❌ Missing WhatsApp API credentials.")
        return

    # 1. Upload the media file to get a media ID
    upload_url = f"https://graph.facebook.com/v18.0/{phone_number_id}/media"

    try:
        async with aiohttp.ClientSession() as session:
            # Read file asynchronously
            async with aiofiles.open(file_path, "rb") as f:
                file_content = await f.read()

            # Prepare form data for upload
            form = aiohttp.FormData()
            form.add_field(
                "file", file_content, filename=file_path, content_type="application/pdf"
            )
            form.add_field("messaging_product", "whatsapp")

            # Upload media
            headers_upload = {"Authorization": f"Bearer {access_token}"}

            async with session.post(
                upload_url, headers=headers_upload, data=form
            ) as response:
                response.raise_for_status()
                upload_data = await response.json()
                media_id = upload_data.get("id")

                if not media_id:
                    print("❌ Failed to get media ID from upload response.")
                    return

                print(f"📄 Media uploaded successfully. ID: {media_id}")

            # 2. Send the document message using the media ID
            send_url = f"https://graph.facebook.com/v18.0/{phone_number_id}/messages"
            headers_send = {
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
            }

            payload = {
                "messaging_product": "whatsapp",
                "to": to_number,
                "type": "document",
                "document": {
                    "id": media_id,
                    "caption": caption,
                    "filename": f"{doc_name}.pdf",
                },
            }

            async with session.post(
                send_url, headers=headers_send, json=payload
            ) as response:
                response.raise_for_status()
                result = await response.json()
                print(f"✅ Document message sent to {to_number}: {result}")

    except aiohttp.ClientError as e:
        print(f"❌ Error in WhatsApp document upload/send: {e}")
        if hasattr(e, "response") and e.response:
            try:
                error_text = await e.response.text()
                print(f"Response body: {error_text}")
            except:
                print("Could not read error response")
    except Exception as e:
        print(f"❌ Unexpected error sending document: {e}")
        import traceback

        traceback.print_exc()


# --- This is the ONLY helper function you need ---
async def send_read_and_typing_indicator(
    message_id: str, access_token: str, phone_number_id: str
):
    """
    Marks a message as read AND displays a typing indicator
    in a single API call, as per the new documentation.

    The typing indicator lasts up to 25 seconds or until a reply is sent.
    """
    # Using v24.0 as shown in your documentation
    url = f"https://graph.facebook.com/v24.0/{phone_number_id}/messages"

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }

    # This payload combines both actions
    payload = {
        "messaging_product": "whatsapp",
        "status": "read",
        "message_id": message_id,
        "typing_indicator": {"type": "text"},
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(url, headers=headers, json=payload)

            # Check for the "success": true in the response body
            if response.status_code == 200 and response.json().get("success"):
                print(f"✅ Sent read receipt and typing indicator for {message_id}.")
            else:
                print(f"⚠️ Failed to send read/typing status: {response.text}")
    except Exception as e:
        print(f"⚠️ Error sending read/typing status: {e}")
