from concurrent.futures import ThreadPoolExecutor
from .observations import capture


def capture_views(runtime, episode, cameras, channel="rgb"):
    def read(role):
        try:
            return capture(runtime, episode, role, channel)
        except Exception as exc:
            if channel == "rgbd":
                try:
                    rgb = capture(runtime, episode, role)
                    return dict(rgb, depth_error=str(exc))
                except Exception as rgb_exc:
                    exc = rgb_exc
            failure = dict(available=False, source=runtime.backend.name, camera=role, error=str(exc))
            runtime.store.record(episode, "observation_error", **failure)
            return failure

    if runtime.backend.name == "piper_sim":
        # All views use one physics clock. Create and release the GL contexts on
        # the calling thread; concurrent GLFW initialization fails on Windows.
        return {role: read(role) for role in cameras}
    with ThreadPoolExecutor(max_workers=len(cameras)) as pool:
        return dict(zip(cameras, pool.map(read, cameras)))
