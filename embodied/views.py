from concurrent.futures import ThreadPoolExecutor
from .observations import capture


def capture_views(runtime, episode, cameras):
    with ThreadPoolExecutor(max_workers=len(cameras)) as pool:
        jobs = {role: pool.submit(capture, runtime, episode, role) for role in cameras}
        return {role: job.result() for role, job in jobs.items()}
