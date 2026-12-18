"""Optional private pipes for running the simulator in a separate Python environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys


class Simulator:
    """Send one request at a time on local pipes. No network services are started."""

    def __init__(self, python, scenes, episodes, gt):
        receive, send = os.pipe()
        try:
            self.proc = subprocess.Popen(
                [python, "-m", "h2e.bridge", str(send), str(scenes), str(episodes), str(gt)],
                pass_fds=(send,),
                stdin=subprocess.PIPE,
                text=True,
            )
        except Exception:
            os.close(receive)
            raise
        finally:
            os.close(send)
        self.reader = os.fdopen(receive)
        try:
            self.episode_count = self._read()
        except Exception:
            self.close()
            raise

    def _read(self):
        line = self.reader.readline()
        if not line:
            raise RuntimeError(
                "Simulator stopped. Check the Habitat interpreter and installed data."
            )
        return json.loads(line)

    def _call(self, name, *args):
        print(json.dumps([name, args]), file=self.proc.stdin, flush=True)
        return self._read()

    def set_episode_by_index(self, i):
        return self._call("episode", i)

    def observe_pano(self):
        return self._call("observe")

    def step(self, action):
        return self._call("step", action)

    def teleport(self, pos, rot, theta, is_stuck):
        return self._call("teleport", pos, rot, theta, is_stuck)

    def evaluate(self):
        return self._call("score")

    def close(self):
        self.reader.close()
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()


def main():
    from .simulator import evaluation_env

    env = evaluation_env(*sys.argv[2:])
    try:
        with os.fdopen(int(sys.argv[1]), "w") as out:
            print(env.episode_count, file=out, flush=True)
            methods = {
                "episode": env.set_episode_by_index,
                "observe": env.observe_pano,
                "step": env.step,
                "teleport": env.teleport,
                "score": env.evaluate,
            }
            for row in sys.stdin:
                name, args = json.loads(row)
                result = methods[name](*args)
                if name == "observe":
                    result = {k: result[k] for k in ("pose", "raw_views")}
                print(json.dumps(result), file=out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
