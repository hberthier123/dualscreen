"""The pointer on the link's own timer, end to end on loopback: the server's link reads a pointer that moves for 2 s,
rests for 2 s and moves for 2 s. Expected: about 240 ticks and datagrams a second while it moves, 60 ticks and 4
datagrams a second at rest, and the client receives what the server sent."""
import os
import pathlib
import socket
import subprocess
import tempfile
import time

root = pathlib.Path(__file__).resolve().parents[1]
subprocess.run(["swift", "build", "-c", "release", "--product", "link-check"], cwd=root, check=True)
binary = root / ".build/release/link-check"
env = dict(os.environ, DUALSCREEN_CHECK_POINTER="1")
with tempfile.TemporaryDirectory() as folder:
    with socket.socket(type=socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    server = subprocess.Popen([binary, "server", port, folder], env=env)
    try:
        deadline = time.monotonic() + 6
        while not (pathlib.Path(folder) / "ready").exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("listener did not start")
            time.sleep(0.02)
        subprocess.run([binary, "client", port, folder], check=True, timeout=35, env=env)
    finally:
        server.terminate()
        server.wait()
