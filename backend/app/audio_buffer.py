class AudioBuffer:
    def __init__(self, seconds=6, sr=16000):
        self.max_bytes = int(seconds * sr * 2)  # int16 bytes
        self.buf = bytearray()

    def add(self, chunk: bytes):
        self.buf.extend(chunk)

    def ready(self) -> bool:
        return len(self.buf) >= self.max_bytes

    def pop(self) -> bytes:
        out = bytes(self.buf[:self.max_bytes])
        self.buf = self.buf[self.max_bytes:]
        return out
