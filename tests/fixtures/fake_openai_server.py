"""Original tiny CPU-only server for lifecycle tests; no request logging."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
args = parser.parse_args()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply({"status": "ok"})
        elif self.path == "/props":
            self.reply({"build_info": "synthetic-build"})
        elif self.path == "/version":
            self.reply({"version": "synthetic-build"})
        else:
            self.reply({"data": [{"id": "synthetic"}]})


HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
