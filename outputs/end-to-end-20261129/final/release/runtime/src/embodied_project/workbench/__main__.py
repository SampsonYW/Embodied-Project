"""Serve the local SO-101 workbench on a loopback address."""
import argparse
from pathlib import Path
import threading
from urllib.parse import quote
import webbrowser

from werkzeug.serving import make_server

from .server import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the workbench in the default browser")
    parser.add_argument("--run", type=Path, help="Open an evaluation directory")
    parser.add_argument("--config", type=Path, help="Open an evaluation recipe in the launcher")
    args = parser.parse_args()
    server = make_server("127.0.0.1", args.port, create_app(), threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/"
    if args.run:
        url += "#results/" + quote("e~" + args.run.name)
    elif args.config:
        url += "#recipe/" + quote(args.config.stem)
    print(url, flush=True)
    if args.open or args.run or args.config:
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
