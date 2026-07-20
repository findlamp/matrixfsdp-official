import os
import unittest
import unittest.mock

from matrix_fsdp.runtime.env_flags import cached_env_value, clear_env_value_cache, parse_bool_flag


class CachedEnvValueTest(unittest.TestCase):
    def setUp(self):
        clear_env_value_cache()
        self.addCleanup(clear_env_value_cache)

    def test_parses_once_for_unchanged_raw_value(self):
        calls = []

        def parse(raw):
            calls.append(raw)
            return parse_bool_flag(raw)

        with unittest.mock.patch.dict(os.environ, {"MATRIX_FSDP_TEST_FLAG": "1"}):
            self.assertTrue(cached_env_value("MATRIX_FSDP_TEST_FLAG", parse))
            self.assertTrue(cached_env_value("MATRIX_FSDP_TEST_FLAG", parse))
        self.assertEqual(calls, ["1"])

    def test_reparses_when_raw_value_changes(self):
        calls = []

        def parse(raw):
            calls.append(raw)
            return parse_bool_flag(raw)

        with unittest.mock.patch.dict(os.environ, {"MATRIX_FSDP_TEST_FLAG": "1"}):
            self.assertTrue(cached_env_value("MATRIX_FSDP_TEST_FLAG", parse))
        with unittest.mock.patch.dict(os.environ, {"MATRIX_FSDP_TEST_FLAG": "0"}):
            self.assertFalse(cached_env_value("MATRIX_FSDP_TEST_FLAG", parse))
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(cached_env_value("MATRIX_FSDP_TEST_FLAG", parse))
        self.assertEqual(calls, ["1", "0", None])

    def test_parse_errors_are_not_cached(self):
        def parse(raw):
            if raw == "bogus":
                raise ValueError("bad flag")
            return parse_bool_flag(raw)

        with unittest.mock.patch.dict(os.environ, {"MATRIX_FSDP_TEST_FLAG": "bogus"}):
            with self.assertRaises(ValueError):
                cached_env_value("MATRIX_FSDP_TEST_FLAG", parse)
            with self.assertRaises(ValueError):
                cached_env_value("MATRIX_FSDP_TEST_FLAG", parse)
        with unittest.mock.patch.dict(os.environ, {"MATRIX_FSDP_TEST_FLAG": "yes"}):
            self.assertTrue(cached_env_value("MATRIX_FSDP_TEST_FLAG", parse))

    def test_parse_bool_flag_default(self):
        self.assertFalse(parse_bool_flag(None))
        self.assertTrue(parse_bool_flag(None, default=True))
        self.assertTrue(parse_bool_flag("on"))
        self.assertFalse(parse_bool_flag("off"))


if __name__ == "__main__":
    unittest.main()
