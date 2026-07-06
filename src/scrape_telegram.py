import asyncio
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from telethon import TelegramClient

load_dotenv(Path(__file__).parent.parent / ".env")

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
CHANNEL = os.environ["TG_CHANNEL"]  # e.g. "https://t.me/channelname" or just "channelname"

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "telegram" / "lvlup"


def sanitize_filename(text, max_len=60):
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = text.strip()[:max_len]
    return text or "untitled"


async def scrape():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = TelegramClient("session", API_ID, API_HASH)

    async with client:
        from telethon.tl.types import PeerChannel
        entity = await client.get_entity(PeerChannel(1730277555))
        print(f"Scraping: {entity.title}")

        count = 0
        async for message in client.iter_messages(entity, reverse=True):
            if not message.text or not message.text.strip():
                continue

            title = sanitize_filename(message.text.split("\n")[0])
            filename = f"{message.id}_{title}.md"
            filepath = OUTPUT_DIR / filename

            date = message.date.strftime("%Y-%m-%d")
            filepath.write_text(
                f"---\nsource: telegram\nchannel: {entity.title}\ndate: {date}\n---\n\n{message.text}",
                encoding="utf-8",
            )
            count += 1
            if count % 100 == 0:
                print(f"  {count} messages saved...")

        print(f"Done. {count} messages saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(scrape())
