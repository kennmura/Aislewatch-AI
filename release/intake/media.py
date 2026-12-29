"""Bounded checks for a single local, self-contained MP4 video stream."""
import math
from .gate import Blocked, require


def check_container(path):
    # Deliberately small accepted subset. Reject text playlists, extra tracks,
    # external data references and fragmented files before a codec is called.
    with path.open("rb") as src:
        def read(at, n):
            src.seek(at)
            data = src.read(n)
            require(len(data) == n, "short_container")
            return data

        def boxes(start, end):
            result = {}
            for _ in range(1024):
                if start == end:
                    return result
                header = read(start, 8)
                size = int.from_bytes(header[:4], "big")
                require(8 <= size <= end - start, "bad_atom")
                result.setdefault(header[4:], []).append((start + 8, start + size))
                start += size
            raise Blocked("too_many_atoms")

        def one(parent, name):
            values = parent.get(name, [])
            require(len(values) == 1, "missing_or_extra_track")
            return values[0]

        top = boxes(0, path.stat().st_size)
        require(set(top) <= {b"ftyp", b"moov", b"mdat", b"free", b"wide"}
                and one(top, b"ftyp")[0] == 8, "unsupported_container")
        one(top, b"mdat")
        movie = boxes(*one(top, b"moov"))
        require(b"mvex" not in movie, "fragmented_video")
        track = boxes(*one(movie, b"trak"))
        media = boxes(*one(track, b"mdia"))
        start, end = one(media, b"hdlr")
        require(end - start >= 12 and read(start + 8, 4) == b"vide", "video_only")
        info = boxes(*one(media, b"minf"))
        start, end = one(boxes(*one(info, b"dinf")), b"dref")
        require(end - start == 20 and read(start, 20) ==
                b"\0\0\0\0\0\0\0\1\0\0\0\x0curl \0\0\0\1", "external_reference")
        start, end = one(boxes(*one(info, b"stbl")), b"stsd")
        require(end - start >= 24 and read(start, 8) == b"\0\0\0\0\0\0\0\1"
                and int.from_bytes(read(start + 8, 4), "big") == end - start - 8
                and read(start + 12, 4) in (b"avc1", b"mp4v", b"hvc1", b"hev1")
                and read(start + 22, 2) == b"\0\1", "unsupported_codec")


def sample(path, signatures):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        require(cap.isOpened(), "decoder_unavailable")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        require(math.isfinite(fps) and 2 <= fps <= 60 and count.is_integer()
                and 10 <= count / fps <= 60 and 32 <= min(w, h)
                and max(w, h) <= 4096 and w * h <= 4096 * 2160, "unsupported_timing_or_size")
        frames, probes = [], []
        # A fractional trim can put both 2 Hz grids entirely out of phase.
        # Bound additional memory to 48 signed bytes per frame plus the probe indices.
        tiles = np.empty((int(count), 6, 8), dtype=np.uint8)
        for i in range(int(count)):
            require(cap.grab(), "decode_failure")
            ok, frame = cap.retrieve()
            require(ok and frame is not None and frame.shape[:2] == (h, w), "decode_failure")
            tile = cv2.resize(frame, (8, 6), interpolation=cv2.INTER_AREA)
            tiles[i] = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            if i >= len(frames) * fps / 2:
                probes.append(i)
                frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                         (128, 96), interpolation=cv2.INTER_AREA))
        require(not cap.grab(), "frame_count_drift")
        vectors = tiles.reshape(len(tiles), -1).astype(np.float32)
        vectors -= vectors.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        require((norms[probes, 0] > 8).sum() >= 3, "uninformative_video")
        packed = np.rint(127 * vectors / np.maximum(1., norms)).astype(np.int8)
        try:
            return signatures(frames), (packed, probes)
        except ValueError:
            raise Blocked("uninformative_video") from None
    finally:
        cap.release()


def phase_overlap(first, second):
    """Screen either direction for three ordered pairs on distinct frame indices."""
    import numpy as np
    for (source, probes), (target, _) in ((first, second), (second, first)):
        x = source[probes].astype(np.float32)
        y = target.astype(np.float32)
        for q in (x, x.reshape(-1, 6, 8)[:, :, ::-1].reshape(-1, 48)):
            hits = (q @ y.T) >= (.83 * 127**2)
            rows = hits[hits.any(axis=1)]
            if len(rows) < 3:
                continue
            # For each middle match find an earlier, lower and a later, higher
            # match. A frozen single frame on either side cannot suffice.
            lower = np.minimum.accumulate(rows.argmax(axis=1))
            upper = len(y) - 1 - np.minimum.accumulate(rows[::-1, ::-1].argmax(axis=1))[::-1]
            i, j = np.nonzero(rows[1:-1])
            if ((j > lower[i]) & (j < upper[i+2])).any():
                return True
    return False
