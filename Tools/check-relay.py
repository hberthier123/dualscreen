"""Run the relay, host and display benchmark locally over three separate processes."""
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time

root=Path(__file__).resolve().parents[1]
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
env=dict(os.environ,RELAY_PORT=str(port))
server=subprocess.Popen(["node","server.mjs"],cwd=root/"Relay",env=env)
try:
    for attempt in range(100):
        try:
            with socket.create_connection(("127.0.0.1",port),0.05):break
        except OSError:time.sleep(.05)
    env["DUALSCREEN_CHECK_RELAY"]=f"ws://127.0.0.1:{port}/room/{secrets.token_hex(32)}"
    subprocess.run(["python3",str(root/"Tools/check-link.py")],env=env,check=True)
finally:
    server.terminate();server.wait()
