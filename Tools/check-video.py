"""Run both authenticated peers on loopback; the temporary directory carries public pins."""
import argparse
import os
import pathlib
import socket
import subprocess
import tempfile
import time

parser=argparse.ArgumentParser()
parser.add_argument("--with-files", action="store_true", help="Transfer 1 GB each way during the recording")
args=parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
subprocess.run(["swift", "build", "-c", "release", "--product", "video-check"], cwd=root, check=True)
binary = root / ".build/release/video-check"
with tempfile.TemporaryDirectory() as folder:
    with socket.socket(type=socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    movie=root / "dist/DualScreen-loopback.mp4"
    movie.parent.mkdir(exist_ok=True)
    server = subprocess.Popen([binary, "host", port, folder, movie])
    try:
        deadline = time.monotonic() + 6
        while not (pathlib.Path(folder) / "ready").exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("listener did not start")
            time.sleep(0.02)
        display = subprocess.Popen([binary, "display", port, folder, movie])
        try:
            if args.with_files:
                deadline = time.monotonic() + 10
                while not (pathlib.Path(folder) / "streaming").exists():
                    if display.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("video did not start")
                    time.sleep(0.03)
                subprocess.run(["swift", "test", "-c", "release", "--filter", "testLargeLoopbackTransferWhenRequested"],
                               cwd=root, env={**os.environ, "DUALSCREEN_GIGABYTE":"1"}, check=True, timeout=60)
                if display.poll() is not None:
                    raise RuntimeError("file benchmark outlasted video")
            if display.wait(timeout=60) != 0:
                raise RuntimeError("display did not finish its recording")
        finally:
            if display.poll() is None:
                display.terminate()
                display.wait()
    finally:
        server.terminate()
        server.wait()
