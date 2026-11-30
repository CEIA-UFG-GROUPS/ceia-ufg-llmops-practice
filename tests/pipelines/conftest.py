import pytest
from prefect.testing.utilities import prefect_test_harness


@pytest.fixture(autouse=True, scope="session")
def prefect_harness():
    """One throwaway Prefect API (temporary SQLite database) for every flow test.

    Starting the harness spawns a local Prefect server, which takes seconds, so it is
    shared by the whole session instead of being started per test.
    """
    with prefect_test_harness(server_startup_timeout=120):
        yield
