from concurrent.futures import ThreadPoolExecutor
from .observations import capture


def capture_views(runtime, episode, cameras):
    with ThreadPoolExecutor(max_workers=len(cameras)) as pool:
        jobs = {role: pool.submit(capture, runtime, episode, role) for role in cameras}
        results = {}
        for role, job in jobs.items():
            try:
                results[role] = job.result()
            except Exception as exc:
                results[role] = dict(
                    available=False,
                    source=runtime.backend.name,
                    camera=role,
                    error=str(exc),
                )
                runtime.store.record(episode, "observation_error", **results[role])
        return results
