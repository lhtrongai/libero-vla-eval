"""Run run_oft_libero_logged.py so that fewer executed actions than the chunk length means the FIRST actions.

The original OpenVLA-OFT script queues each predicted chunk with
    action_queue = deque(maxlen=cfg.num_open_loop_steps); action_queue.extend(actions)
A deque with maxlen drops items from the left, so with --num_open_loop_steps N < chunk length the queue keeps the
LAST N actions of the chunk, not the first N. With N = 1 the policy executes the 8th predicted action (0.35 s ahead
at 20 Hz) at every step instead of the current one.

This launcher replaces only the name `deque` inside the imported OFT script by a deque whose extend() keeps the
first maxlen items, then runs run_oft_libero_logged.py unchanged. With N equal to the chunk length (8, the default)
nothing changes: the whole chunk is queued in order, exactly as before. The original OFT script is never edited.

Usage: same as run_oft_libero_logged.py, e.g.
    OUT_DIR=/path python run_oft_libero_logged_first_actions.py --num_open_loop_steps 1 <other OFT arguments>
"""
import os
import runpy
import sys
from collections import deque

OFT_ROOT = os.environ.get("OFT_ROOT", "/workspace/openvla-oft")
sys.path.insert(0, OFT_ROOT)
import experiments.robot.libero.run_libero_eval as rle  # noqa: E402


class FirstActionsDeque(deque):
    """deque(maxlen=N) whose extend() keeps the first N items instead of the last N."""

    def extend(self, items):
        items = list(items)
        if self.maxlen is not None:
            items = items[: self.maxlen]
        super().extend(items)


assert rle.deque is deque, "the OFT script no longer imports collections.deque under this name"
rle.deque = FirstActionsDeque
print("[open-loop] the first num_open_loop_steps actions of each chunk are executed", flush=True)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.argv[0] = os.path.join(here, "run_oft_libero_logged.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
