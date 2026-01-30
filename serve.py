#!/usr/bin/env python3
"""
Simple HTTP server to view SoundSort
"""
import http.server
import socketserver
import webbrowser
import os
import time
import signal
import subprocess
from threading import Timer

PORT = 8000
OPEN_DELAY = 1.0

class soundsortHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/data':
            try:
                with open('soundsort_data.json', 'r') as f:
                    data = f.read()
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.send_header('Access-Control-Allow-Origin','*')
                self.send_header('Cache-Control','no-cache')
                self.end_headers()
                self.wfile.write(data.encode())
            except FileNotFoundError:
                self.send_response(404)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(b'{"error":"Data file not found"}')
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(f'{{"error":"{str(e)}"}}'.encode())
        else:
            super().do_GET()

    def do_POST(self):
        self.send_error(405, 'Method Not Allowed')

def open_browser():
    print('[SoundSort] Opening browser...')
    webbrowser.open(f'http://localhost:{PORT}/index.html')

def kill_port(port):
    try:
        result = subprocess.run(
            ['lsof', '-ti', f':{port}'],
            capture_output=True,
            text=True
        )

        if result.returncode == 0 and result.stdout.strip():
            pids = result.stdout.strip().split('\n')
            for pid in pids:
                try:
                    print(f'[SoundSort] Killing process {pid} on port {port}')
                    os.kill(int(pid), signal.SIGTERM)
                    time.sleep(0.5)
                except ProcessLookupError:
                    pass
                except Exception as e:
                    print(f'[SoundSort] Error killing process {pid}: {e}')
            return True
        return False
    except FileNotFoundError:
        try:
            result = subprocess.run(
                ['fuser', '-k', f'{port}/tcp'],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print(f'[SoundSort] Killed process on port {port}')
                time.sleep(0.5)
                return True
        except FileNotFoundError:
            print('[SoundSort] Warning: Neither lsof nor fuser available to kill port')
    except Exception as e:
        print(f'[SoundSort] Error checking port: {e}')
    return False

os.chdir(os.path.dirname(os.path.abspath(__file__)))

Handler = soundsortHandler

print(f"[SoundSort] Checking port {PORT}...")
kill_port(PORT)

print(f"[SoundSort] Starting server at http://localhost:{PORT}")
print(f"[SoundSort] Press Ctrl+C to stop")

socketserver.TCPServer.allow_reuse_address = True

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    Timer(OPEN_DELAY, open_browser).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[SoundSort] Server stopped")
