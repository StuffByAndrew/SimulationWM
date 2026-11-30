"""Copy an exec-server WebSocket byte stream between two connected sockets."""
import contextlib
import select


def relay(left, right):
    with left, right, contextlib.suppress(ConnectionError, OSError):
        while True:
            ready, _, _ = select.select((left, right), (), ())
            for source in ready:
                data = source.recv(65536)
                if not data:
                    return
                (right if source is left else left).sendall(data)
