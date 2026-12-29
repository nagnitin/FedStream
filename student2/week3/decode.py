"""Headless real-time playback of fixed quality schedules on loopback."""

import asyncio as aio
import csv, tempfile
from pathlib import Path
import sys
from time import monotonic as clock
from student3.week2.phones import load_phone
from together.week3.common import save

HERE = Path(__file__).parent
PHONES = ("phone_002", "phone_006", "phone_044", "phone_088", "phone_125")


async def trial(folder, phone, mode, schedule):
    segment = int(schedule[0]["segment"])
    rates = [v * 125000 for _, v in load_phone(phone)[segment][10:]]
    assert len(schedule) == 48
    queue = aio.Queue(14)
    logs = []

    async def serve(reader, writer):
        try:
            for i, row in enumerate(schedule):
                req = await reader.readuntil(b"\r\n\r\n")
                assert req.startswith(f"GET /{i} ".encode())
                payload = (folder / f"{row['kbps']}-{i:02d}.mp4").read_bytes()
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
                )
                pos = 0
                while pos < len(payload):
                    elapsed = clock() - start
                    rate = rates[int(elapsed)]
                    dt = min(0.025, int(elapsed) + 1 - elapsed)
                    n = min(len(payload) - pos, int(rate * dt))
                    await aio.sleep(n / rate if n else dt)
                    writer.write(payload[pos : pos + n])
                    await writer.drain()
                    pos += n
        finally:
            writer.close()

    async def fetch(port):
        reader, writer = await aio.open_connection("127.0.0.1", port)
        try:
            for i, row in enumerate(schedule):
                sent = clock()
                writer.write(f"GET /{i} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
                header = await reader.readuntil(b"\r\n\r\n")
                size = int(header.split(b"Content-Length: ")[1].split()[0])
                data = await reader.readexactly(size)
                received = clock()
                with tempfile.NamedTemporaryFile(suffix=".mp4") as media:
                    media.write(data)
                    media.flush()
                    proc = await aio.create_subprocess_exec(
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        media.name,
                        "-threads",
                        "1",
                        "-pix_fmt",
                        "yuv420p",
                        "-f",
                        "rawvideo",
                        "pipe:1",
                        stdin=aio.subprocess.PIPE,
                        stdout=aio.subprocess.PIPE,
                    )
                    frames, _ = await proc.communicate()
                assert proc.returncode == 0 and len(frames) == 40 * 86400
                await queue.put(
                    (
                        frames,
                        dict(
                            phone=phone,
                            mode=mode,
                            chunk=i + 1,
                            kbps=row["kbps"],
                            bytes=size,
                            transfer_s=received - sent,
                            decode_s=clock() - received,
                            simulated_rebuf_s=row["rebuf_s"],
                        ),
                    )
                )
        finally:
            writer.close()

    async def play():
        for i in range(48):
            empty = queue.empty()
            wait_start = clock()
            frames, row = await queue.get()
            now = clock()
            row.update(
                startup_s=now - start if not i else 0,
                stall_s=now - wait_start if i and empty else 0,
            )
            logs.append(row)
            for j in range(40):
                frame = memoryview(frames)[j * 86400 : (j + 1) * 86400]
                assert len(frame) == 86400
                await aio.sleep(max(0, now + (j + 1) / 10 - clock()))
            row["play_s"] = clock() - now

    async with await aio.start_server(serve, "127.0.0.1", 0) as server:
        start = clock()
        await aio.gather(fetch(server.sockets[0].getsockname()[1]), play())
    print(phone, mode, len(logs), sum(x["stall_s"] for x in logs), flush=True)
    return logs


async def main(folder):
    with (HERE / "playback_inputs.csv").open() as f:
        rows = list(csv.DictReader(f))
    trials = await aio.gather(
        *(
            trial(folder, p, m, [r for r in rows if r["phone"] == p and r["mode"] == m])
            for p in PHONES
            for m in ("default", "lstm_cap")
        )
    )
    save(HERE / "decode_log.csv", [r for trial_rows in trials for r in trial_rows])


if __name__ == "__main__":
    aio.run(main(Path(sys.argv[1])))
