"""Run both authenticated peers on loopback; the temporary directory carries public pins."""
import pathlib
import socket
import subprocess
import tempfile
import time

root = pathlib.Path(__file__).resolve().parents[1]
subprocess.run(["swift", "build", "-c", "release", "--product", "link-check"], cwd=root, check=True)
binary = root / ".build/release/link-check"
with tempfile.TemporaryDirectory() as folder:
    with socket.socket(type=socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    server = subprocess.Popen([binary, "server", port, folder])
    try:
        deadline = time.monotonic() + 6
        while not (pathlib.Path(folder) / "ready").exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("listener did not start")
            time.sleep(0.02)
        subprocess.run([binary, "client", port, folder], check=True, timeout=35)
    finally:
        server.terminate()
        server.wait()
