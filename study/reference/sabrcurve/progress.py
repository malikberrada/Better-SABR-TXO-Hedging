import contextlib
import sys
import threading
import time


class Progress:
    def __init__(self, mode="auto"):
        self.mode = mode
        self.tty = mode == "always" or (mode == "auto" and sys.stderr.isatty())
        self.lock = threading.RLock()

    @contextlib.contextmanager
    def stage(self, label, total):
        start = time.monotonic()
        state = [0, "", 0.0]
        stop = threading.Event()

        def show(force=False):
            with self.lock:
                if self.mode == "off":
                    return
                now = time.monotonic()
                if not force and now - state[2] < (0.25 if self.tty else 5):
                    return
                state[2] = now
                n, detail = state[:2]
                elapsed = now - start
                frac = min(1, n / total) if total else 0
                length = 18
                if n:
                    seconds = max(0, round(elapsed * (total - n) / n))
                    eta = (
                        f"{seconds // 60}m {seconds % 60:02d}s"
                        if seconds >= 60
                        else f"{seconds}s"
                    )
                else:
                    eta = "?"
                line = f"{label} [{'#' * int(length * frac)}{'-' * (length - int(length * frac))}] {n}/{total} {100 * frac:5.1f}% | {elapsed:.1f}s | ETA {eta} | {detail}"
                if self.tty:
                    print(
                        "\r" + line[:210].ljust(150),
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(line, file=sys.stderr, flush=True)

        def update(n, detail=""):
            with self.lock:
                state[0] = n
                state[1] = str(detail)
                show()

        def beat():
            while not stop.wait(5):
                show(True)

        thread = None
        if self.mode != "off":
            thread = threading.Thread(target=beat, daemon=True)
            thread.start()
        show(True)
        try:
            yield update
        except BaseException:
            with self.lock:
                state[1] = "interrupted | " + str(state[1])
                show(True)
            raise
        else:
            update(total, state[1])
            show(True)
        finally:
            stop.set()
            if thread:
                thread.join()
            if self.tty:
                print(file=sys.stderr, flush=True)
