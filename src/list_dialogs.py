import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from telethon import TelegramClient

load_dotenv(Path(__file__).parent.parent / ".env")


async def main():
    async with TelegramClient("session", int(os.environ["TG_API_ID"]), os.environ["TG_API_HASH"]) as client:
        async for dialog in client.iter_dialogs():
            print(dialog.id, dialog.name)


asyncio.run(main())
