import pandas as pd
import json
from typing import AsyncGenerator, List
import aiofiles
import io

class IngestionService:
    @staticmethod
    async def process_file(
        file_content: bytes, filename: str, chunk_size: int = 100
    ) -> AsyncGenerator[List[str], None]:
        """
        Reads a file (CSV or JSONL) and yields chunks of text data.
        Assumes 'text' column for CSV or 'text' key for JSONL.
        """
        if filename.endswith(".csv"):
            # Pandas is synchronous, but for chunks we can maybe wrap or just read
            # For high concurrency, we might want to offload to threadpool if files are huge
            # For simplicity in this demo, reading in memory then chunking.
            df = pd.read_csv(io.BytesIO(file_content))
            texts = df["text"].tolist() if "text" in df.columns else df.iloc[:, 0].tolist()
            
            for i in range(0, len(texts), chunk_size):
                yield texts[i : i + chunk_size]

        elif filename.endswith(".jsonl"):
            # Streaming JSONL processing
            texts = []
            async for line in io.BytesIO(file_content):
                try:
                    data = json.loads(line)
                    text = data.get("text", "")
                    if text:
                        texts.append(text)
                    if len(texts) >= chunk_size:
                        yield texts
                        texts = []
                except json.JSONDecodeError:
                    continue
            if texts:
                yield texts
        else:
            raise ValueError("Unsupported file format. Use .csv or .jsonl")
