#!/usr/bin/env python3
"""
Simple HTTP server for KS AMC V1 Looping Flash chat webtest.
Serves on port 8080 with demo API endpoint.
"""

import http.server
import socketserver
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs

PORT = 8080
DIRECTORY = Path(__file__).parent

class ChatHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)

    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self.path = '/index.html'
        return super().do_GET()

    def do_POST(self):
        if self.path == '/api/chat':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length).decode('utf-8')
            try:
                data = json.loads(body)
                message = data.get('message', '').strip()
            except:
                message = ''

            if not message:
                response = {'error': 'Empty message'}
                status = 400
            else:
                # Demo response - echo with model info
                response = {
                    'response': f'You said: "{message}"\n\n'
                                f'[KS AMC V1 Looping Flash - Demo Mode]\n'
                                f'Architecture: 2 Prefix → 4 Recurrent × 3 → 2 Suffix = 16 effective depth\n'
                                f'MoE: 8 routed + 1 shared experts, Top-2 routing\n'
                                f'Connect to real model endpoint for actual inference.',
                    'model': 'KS AMC V1 Looping Flash'
                }
                status = 200

            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Custom logging
        print(f"[{time.strftime('%H:%M:%S')}] {format % args}")

if __name__ == '__main__':
    import time
    with socketserver.TCPServer(("", PORT), ChatHandler) as httpd:
        print(f"KS AMC V1 Looping Flash WebTest")
        print(f"Serving on http://localhost:{PORT}")
        print(f"Directory: {DIRECTORY}")
        print(f"Press Ctrl+C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down...")