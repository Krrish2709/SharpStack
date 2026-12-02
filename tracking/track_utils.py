"""Small I/O helpers shared by detection and tracking scripts."""


def retry(fn, tries=8):
    """Retry a write that fails with 'OSError: [Errno 14] Bad address'."""
    import errno, time
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if e.errno != errno.EFAULT or i == tries - 1:
                raise
            print(f"[track_utils] Errno 14 on write, retry {i + 1}", flush=True)
            time.sleep(2 * (i + 1))


def safe_to_csv(df, path, **kw):
    retry(lambda: df.to_csv(path, index=False, **kw))
