"""Pass one typed moderation request to the bot over a local Unix socket."""

import asyncio
import json
import logging
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from run4221.agent import review_access
from run4221.agent.submit_review import Verdict, submit_moderated_review

MAX_BYTES = 32768


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    access: SecretStr
    verdict: Verdict
    preview: str = Field(min_length=1, max_length=4096)


def _socket(state: Path) -> Path:
    return state.with_name("status.sock")


async def send_decision(state: Path, access: str, verdict: Verdict, preview: str) -> dict:
    payload = json.dumps(
        {"access": access, "verdict": verdict.model_dump(mode="json"), "preview": preview},
        ensure_ascii=False,
    ).encode()
    if len(payload) > MAX_BYTES:
        return {"status": "human", "reason": "request_too_large"}
    try:
        async with asyncio.timeout(25):
            reader, writer = await asyncio.open_unix_connection(_socket(state), limit=1024)
            try:
                writer.write(payload + b"\n")
                await writer.drain()
                return json.loads(await reader.readline())
            finally:
                writer.close()
    except (OSError, ValueError):
        # A lost response after a commit must never cause a second submission.
        return {"status": "unknown", "reason": "check_queue_before_any_action"}


async def start_review_socket(state: Path, database: Path) -> asyncio.Server:
    """Run in the bot only. Credentials and requests never go to logs or disk."""
    path = _socket(state)
    if path.is_socket():
        path.unlink()
    elif path.exists() or path.is_symlink():
        raise ValueError("Unexpected file at the review socket location")

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            async with asyncio.timeout(5):
                request = _Request.model_validate_json(await reader.readuntil(b"\n"))
            if not review_access.lookup(
                state, "access", request.access.get_secret_value(), moderate=True
            ):
                result = {"status": "human", "reason": "unauthorized"}
            else:
                result = await asyncio.to_thread(
                    submit_moderated_review,
                    database,
                    request.verdict,
                    approved_preview=request.preview,
                )
            writer.write(json.dumps(result).encode() + b"\n")
            await writer.drain()
        except Exception as exc:
            logging.getLogger(__name__).warning("Status decision failed (%s)", type(exc).__name__)
        finally:
            writer.close()

    server = await asyncio.start_unix_server(
        accept, path=path, limit=MAX_BYTES, start_serving=False
    )
    try:
        path.chmod(0o600)
        if path.stat().st_uid != state.stat().st_uid:
            os.chown(path, state.stat().st_uid, -1)
        await server.start_serving()
        return server
    except BaseException:
        server.close()
        raise
