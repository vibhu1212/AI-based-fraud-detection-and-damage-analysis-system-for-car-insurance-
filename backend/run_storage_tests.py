import sys
from unittest.mock import MagicMock

# Mock out dependencies to run tests
sys.modules['pydantic_settings'] = MagicMock()
sys.modules['sqlalchemy'] = MagicMock()
sys.modules['sqlalchemy.ext.declarative'] = MagicMock()
sys.modules['sqlalchemy.orm'] = MagicMock()
sys.modules['cv2'] = MagicMock()

import pytest
if __name__ == "__main__":
    pytest.main(["tests/test_storage_traversal.py"])
