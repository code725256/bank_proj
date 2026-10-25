from contextlib import redirect_stdout
from io import StringIO
import unittest

from server import selfcheck


class SelfCheckTests(unittest.TestCase):
    """The pre-demo command must stay green on a healthy project."""

    def test_every_check_passes(self):
        output = StringIO()
        with redirect_stdout(output):
            code = selfcheck.main()
        self.assertEqual(code, 0, output.getvalue())
        self.assertNotIn("ОШИБКА", output.getvalue())


if __name__ == "__main__":
    unittest.main()
