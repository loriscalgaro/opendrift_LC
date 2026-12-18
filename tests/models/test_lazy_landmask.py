"""Global landmask creation is deferred until the default crossing path needs it."""
import subprocess
import sys

import numpy as np

from opendrift.models.basemodel import coastline_crossing
from opendrift.readers import reader_global_landmask


def test_import_does_not_initialize_global_landmask():
    subprocess.run([sys.executable, '-c', '''
from opendrift.readers import reader_global_landmask

def unexpected():
    raise AssertionError('Global mask was requested during BaseModel import')

reader_global_landmask.get_mask = unexpected
from opendrift.models import basemodel
'''], check=True)


def test_supplied_mask_never_requests_global_landmask(monkeypatch):
    def unexpected():
        raise AssertionError('Supplied mask must not initialize the global mask')

    monkeypatch.setattr(reader_global_landmask, 'get_mask', unexpected)
    x, y = coastline_crossing([0.], [0.], [1.], [0.], .25,
                             mask_provider=lambda x, y: (x >= .5).astype(int))
    np.testing.assert_array_equal(x, [.5])
    np.testing.assert_array_equal(y, [0.])


def test_default_mask_requested_only_for_nonempty_crossing(monkeypatch):
    calls = []

    class Mask:
        def contains_many(self, x, y):
            return x >= .5

    def get_mask():
        calls.append(True)
        return Mask()

    monkeypatch.setattr(reader_global_landmask, 'get_mask', get_mask)
    coastline_crossing([0.], [0.], [0.], [0.], .25)
    assert not calls
    x, y = coastline_crossing([0.], [0.], [1.], [0.], .25)
    assert calls == [True]
    # The original default path samples four points, including endpoints.
    np.testing.assert_allclose(x, [2/3])
    np.testing.assert_array_equal(y, [0.])
