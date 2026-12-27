"""Process pool with one progress bar per stage. Works on Windows, macOS and Linux."""
import multiprocessing as mp
import os

from tqdm import tqdm

# Windows cannot wait on more than 63 handles, two of which the pool needs itself
MAX_WORKERS = 61 if os.name == "nt" else 10**6


def default_workers():
    return max(1, min(os.cpu_count() or 1, MAX_WORKERS))


def _call(job):
    function, index, task = job
    return index, function(task)


class Runner:
    """Runs lists of independent tasks; workers=1 runs them in this process."""

    def __init__(self, workers):
        self.workers = max(1, min(workers, MAX_WORKERS))
        # "spawn" is the only method on Windows; using it everywhere gives the same behaviour
        self.pool = mp.get_context("spawn").Pool(self.workers) if self.workers > 1 else None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if self.pool:
            if exc_type:
                self.pool.terminate()
            else:
                self.pool.close()
            self.pool.join()

    def run(self, title, function, tasks):
        """Returns {task: result}. The bar advances as soon as any core finishes a task."""
        tasks = list(tasks)
        jobs = [(function, i, t) for i, t in enumerate(tasks)]
        results = self.pool.imap_unordered(_call, jobs) if self.pool else map(_call, jobs)
        out = {}
        for i, value in tqdm(results, total=len(jobs), desc=title, unit="task", dynamic_ncols=True):
            out[tasks[i]] = value
        return {t: out[t] for t in tasks}
