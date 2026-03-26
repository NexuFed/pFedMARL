import multiprocessing.pool as mpp
from multiprocessing import Pool

import tqdm


# istarmap.py for Python 3.8+
def istarmap(self, func, iterable, chunksize=1):
    """starmap-version of imap"""
    self._check_running()
    if chunksize < 1:
        raise ValueError("Chunksize must be 1+, not {0:n}".format(chunksize))

    task_batches = mpp.Pool._get_tasks(func, iterable, chunksize)
    result = mpp.IMapIterator(self)
    self._taskqueue.put(
        (
            self._guarded_task_generation(result._job, mpp.starmapstar, task_batches),
            result._set_length,
        )
    )
    return (item for chunk in result for item in chunk)


mpp.Pool.istarmap = istarmap


def foo(a, b):
    for _ in range(int(50e6)):
        pass
    return a, b


if __name__ == "__main__":
    with Pool(4) as pool:
        iterable = [(i, "x") for i in range(10)]
        for _ in tqdm.tqdm(pool.istarmap(foo, iterable), total=len(iterable)):
            pass
