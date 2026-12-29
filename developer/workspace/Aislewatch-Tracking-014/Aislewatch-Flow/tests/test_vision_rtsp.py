"""In-process, single-session RTSP fixture. No real devices or LAN access."""
import base64
import os
from unittest.mock import patch
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest

from edge import vision

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "shelf-test.mp4"


def nals():
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(SAMPLE), "-an", "-threads", "1",
        "-c:v", "libx264", "-preset", "ultrafast", "-x264-params",
        "bframes=0:keyint=15:aud=1", "-f", "h264", "pipe:1"])
    return [nal for nal in re.split(b"\x00\x00\x00?\x01", raw) if nal]


def serve(listener, units, on_frame=None):
    """Subset of RTSP 1.0 with interleaved RTP and H.264 single-NAL packets."""
    params = [next(nal for nal in units if nal[0] & 31 == t) for t in (7,8)]
    sprop = ",".join(base64.b64encode(p).decode() for p in params)
    sdp = ("v=0\r\no=- 99 1 IN IP4 127.0.0.1\r\ns=Synthetic shelf\r\n"
           "c=IN IP4 127.0.0.1\r\nt=0 0\r\na=control:*\r\n"
           "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
           f"a=fmtp:96 packetization-mode=1;sprop-parameter-sets={sprop}\r\n"
           "a=control:track1\r\n")
    conn, _ = listener.accept()
    with conn:
        conn.settimeout(5)
        with conn.makefile("rb") as stream:
            while True:
                method = stream.readline(500).split()[0].decode()
                headers = {}
                while line := stream.readline(1000).strip():
                    k, val = line.decode().split(":", 1)
                    headers[k.lower()] = val.strip()
                head = f"RTSP/1.0 200 OK\r\nCSeq: {headers['cseq']}\r\n"
                body = ""
                if method == "OPTIONS":
                    head += "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"
                elif method == "DESCRIBE":
                    head += f"Content-Type: application/sdp\r\nContent-Length: {len(sdp)}\r\n"
                    body = sdp
                elif method == "SETUP":
                    head += "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: 123456\r\n"
                elif method == "PLAY":
                    head += "Session: 123456\r\nRange: npt=0-\r\n"
                conn.sendall((head+"\r\n"+body).encode())
                if method == "PLAY":
                    break

            # Source timestamp frequency is 90000 Hz, video is 15 fps.
            ts = 0
            for seq, nal in enumerate(units):
                t = nal[0] & 31
                if t == 9:
                    if on_frame is not None:
                        on_frame(ts // 6000)
                    ts += 6000
                marker = 128 if t in (1,5) else 0
                packet = struct.pack("!BBHII", 128, 96+marker, seq+1, ts, 1234) + nal
                conn.sendall(struct.pack("!BBH", 36, 0, len(packet)) + packet)
                if on_frame is None:
                    time.sleep(.001)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
@patch.dict(os.environ, AISLEWATCH_POSE_MODEL="")
class StreamTest(unittest.TestCase):
    def test_loopback_and_disconnect(self):
        # Feed the actual decoder. Direct library test bypasses the API's
        # separate private-camera address validation just for loopback.
        with socket.socket() as listener, tempfile.TemporaryDirectory() as tmp:
            listener.settimeout(5)
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            server = threading.Thread(target=serve, args=(listener,nals()), daemon=True)
            server.start()
            states, previews, events = [], [], []
            try:
                with self.assertRaisesRegex(vision.VisionError, "interrupted"):
                    vision.run(f"rtsp://127.0.0.1:{listener.getsockname()[1]}/feed", True,
                               [0,0,1,1], 50, Path(tmp), threading.Event(),
                               previews.append, events.append, states.append)
            finally:
                server.join(timeout=6)
            self.assertEqual(states, ["online"])
            self.assertGreaterEqual(len(previews), 6)
            self.assertEqual([e["kind"] for e in events], ["shelf_change"])
