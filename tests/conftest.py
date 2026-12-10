import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from drl.env import GodotEnv
from drl.mock import MockGodot


@pytest.fixture()
def mock_server():
    srv = MockGodot().start()
    yield srv
    srv.stop()


@pytest.fixture()
def env(mock_server):
    e = GodotEnv(port=mock_server.port, connect_timeout=5.0)
    yield e
    e.close()
