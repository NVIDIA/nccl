# SPDX-License-Identifier: Apache-2.0
"""Run with python3 test_monitor.py /path/to/ncclras."""

import select
import socket
import subprocess
import sys


def check_monitor(binary):
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(5)
        cmd = [binary, "-h", "127.0.0.1", "-p", str(server.getsockname()[1]), "-m"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as client:
            try:
                conn, _ = server.accept()
                with conn, conn.makefile("rb") as requests:
                    conn.settimeout(5)
                    hello = requests.readline()
                    assert hello.startswith(b"CLIENT PROTOCOL ")
                    conn.sendall(hello.replace(b"CLIENT", b"SERVER", 1))
                    assert requests.readline() == b"MONITOR\n"

                    # A complete event must be visible even if the next one is incomplete.
                    conn.sendall(b"OK\njoined\nlef")
                    assert select.select([client.stdout], [], [], 2)[0], "first event stalled"
                    conn.sendall(b"t\n")

                assert client.wait(timeout=5) == 0
                assert client.stdout.read() == b"joined\nleft\n"
            finally:
                if client.poll() is None:
                    client.kill()


if __name__ == "__main__":
    check_monitor(sys.argv[1])
